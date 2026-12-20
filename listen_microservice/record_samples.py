"""Record pop-free, DC-blocked personal wake-word and negative speech samples."""

from __future__ import annotations

import os
import sys
import threading
import time
import wave
from typing import List, Optional

import numpy as np
import pyaudio

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from listen_microservice.stream_manager import (  # noqa: E402
    list_input_devices,
    resolve_input_device,
)
from listen_microservice.wake_word_detector import (  # noqa: E402
    compute_rms,
    condition_full_clip,
)

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK = 1024
RECORD_SECONDS = 1.6
NEGATIVE_SECONDS = 8.0

OUTPUT_DIR = os.path.join(BASE_DIR, "user_samples")
NEGATIVES_DIR = os.path.join(OUTPUT_DIR, "negatives")


def drain_stream(stream: pyaudio.Stream) -> None:
    """Discard queued audio so each clip begins cleanly without stale frames."""
    try:
        avail = stream.get_read_available()
        if avail > 0:
            stream.read(avail, exception_on_overflow=False)
    except Exception:
        pass


def calibrate_ambient_noise(stream: pyaudio.Stream) -> float:
    """Measure 1.0s of DC-blocked room noise floor and warm up hardware stream."""
    frames: List[bytes] = []
    # Discard first 500ms of startup transient after opening PyAudio stream
    warmup_chunks = int((SAMPLE_RATE * 0.5) / CHUNK)
    for _ in range(warmup_chunks):
        stream.read(CHUNK, exception_on_overflow=False)

    print("📏 Measuring ambient room noise for 1 second (stay quiet)...", flush=True)
    num_chunks = int(SAMPLE_RATE / CHUNK)
    for _ in range(num_chunks):
        frames.append(stream.read(CHUNK, exception_on_overflow=False))

    raw = np.frombuffer(b"".join(frames), dtype=np.int16)
    cleaned = condition_full_clip(raw, sample_rate=SAMPLE_RATE)
    ambient_rms = compute_rms(cleaned)
    print(f"    Ambient DC-blocked noise floor RMS: {int(ambient_rms)}\n")
    return ambient_rms


def test_microphone_level(stream: pyaudio.Stream) -> None:
    print("-" * 65)
    print(" 🔊 LIVE MICROPHONE TEST (Say 'Dhatri' or 'Hello', then press [ENTER])")
    print("-" * 65)

    stop_event = threading.Event()

    def wait_for_enter() -> None:
        input()
        stop_event.set()

    threading.Thread(target=wait_for_enter, daemon=True).start()
    drain_stream(stream)
    while not stop_event.is_set():
        data = stream.read(CHUNK, exception_on_overflow=False)
        cleaned = condition_full_clip(
            np.frombuffer(data, dtype=np.int16), sample_rate=SAMPLE_RATE
        )
        rms = compute_rms(cleaned)
        bar_len = 25
        val = min(int((rms / 3000.0) * bar_len), bar_len)
        bar = "#" * val + "-" * (bar_len - val)
        status = "Silent" if rms < 150 else ("Good" if rms < 3500 else "Very Loud")
        sys.stdout.write(
            f"\rMic Level: [{bar}] RMS: {int(rms):4d} ({status:9s})  [Enter to continue]"
        )
        sys.stdout.flush()
    print("\n[OK] Microphone verified!\n")


def record_clip(
    audio: pyaudio.PyAudio,
    stream: pyaudio.Stream,
    filename: str,
    seconds: float,
    prompt_label: str,
) -> tuple[float, float]:
    """Record from the already-warm open stream, DC-block, save WAV, return (avg_rms, peak_rms)."""
    drain_stream(stream)
    print(f"   🔴 Recording... {prompt_label}", end="", flush=True)

    frames: List[bytes] = []
    num_chunks = max(1, int((SAMPLE_RATE / CHUNK) * seconds))
    for _ in range(num_chunks):
        frames.append(stream.read(CHUNK, exception_on_overflow=False))

    print(" [Done!]", flush=True)
    raw = np.frombuffer(b"".join(frames), dtype=np.int16)
    cleaned = condition_full_clip(raw, sample_rate=SAMPLE_RATE)

    chunk_rms = [
        compute_rms(cleaned[i : i + 1280])
        for i in range(0, max(1, len(cleaned) - 1279), 1280)
    ]
    avg_rms = compute_rms(cleaned)
    peak_rms = max(chunk_rms) if chunk_rms else avg_rms

    with wave.open(filename, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(audio.get_sample_size(pyaudio.paInt16))
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(cleaned.tobytes())

    return avg_rms, peak_rms


def play_clip(audio: pyaudio.PyAudio, filename: str) -> None:
    try:
        with wave.open(filename, "rb") as wf:
            out_stream = audio.open(
                format=audio.get_format_from_width(wf.getsampwidth()),
                channels=wf.getnchannels(),
                rate=wf.getframerate(),
                output=True,
            )
            data = wf.readframes(1024)
            print("   🔈 Playing back sample...", end="", flush=True)
            while data:
                out_stream.write(data)
                data = wf.readframes(1024)
            out_stream.stop_stream()
            out_stream.close()
            print(" [Playback finished]")
    except Exception as exc:
        print(f" [Playback error: {exc}]")


def _positive_prompt(idx: int) -> str:
    if idx <= 10:
        return "Say 'Dhatri' naturally (vary distance & tone)"
    if idx <= 15:
        return "Say 'Hey Dhatri' or 'Dhatri' faster/softer"
    if idx <= 20:
        return "Say 'Dhatri, repu 5pm ki meeting pettu' (Tenglish/Telugu accent)"
    return "Say 'Dhatri, what time is it?' or 'Dhatri, kal reminder lagao' (mixed)"


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(NEGATIVES_DIR, exist_ok=True)
    audio = pyaudio.PyAudio()

    print("=" * 65)
    print("       🎙️  RECORD CLEAN VOICE SAMPLES FOR 'DHATRI'       ")
    print("=" * 65)

    dev_index, dev_name, _, warn = resolve_input_device(audio)
    if warn:
        print(f"[Notice] {warn}")
    print(f"\n[Microphone Auto-Selected]: Device [{dev_index}] -> '{dev_name}'")

    devices = list_input_devices(audio)
    for dev in devices:
        tags = []
        if dev["index"] == dev_index:
            tags.append("ACTIVE")
        if dev["is_virtual"]:
            tags.append("Virtual")
        suffix = f" <== {', '.join(tags)}" if tags else ""
        print(f"  [{dev['index']}] {dev['name']}{suffix}")

    choice = input(f"\nPress [ENTER] to use [{dev_index}], or enter device number: ").strip()
    if choice.isdigit():
        chosen = [d for d in devices if d["index"] == int(choice)]
        if chosen:
            dev_index = chosen[0]["index"]
            dev_name = chosen[0]["name"]
            print(f"Selected: [{dev_index}] {dev_name}")

    stream: Optional[pyaudio.Stream] = None
    try:
        stream = audio.open(
            format=pyaudio.paInt16,
            channels=CHANNELS,
            rate=SAMPLE_RATE,
            input=True,
            input_device_index=dev_index,
            frames_per_buffer=CHUNK,
        )
        ambient_rms = calibrate_ambient_noise(stream)
        test_microphone_level(stream)

        min_valid_peak = max(ambient_rms * 2.0, 200.0)
        print("=" * 65)
        print("Part 1: Positive Wake-Word Samples (25 clips recommended)")
        print(" - Kept clean on one open stream (no hardware startup pop).")
        print(" - Clips without clear speech energy will be flagged.")
        print("=" * 65)

        num_samples = 25
        current = 1
        while current <= num_samples:
            target_path = os.path.join(OUTPUT_DIR, f"dhatri_{current:02d}.wav")
            prompt_text = _positive_prompt(current)
            print(f"\n[Positive {current}/{num_samples}] {prompt_text}")
            cmd = input("Press [ENTER] to record (or 's' to skip to negatives, 'q' to quit): ").strip().lower()
            if cmd == "q":
                return
            if cmd == "s":
                break

            time.sleep(0.1)
            avg_rms, peak_rms = record_clip(
                audio, stream, target_path, RECORD_SECONDS, prompt_text
            )
            if peak_rms < min_valid_peak:
                print(
                    f"   ⚠️ WARNING: Speech too quiet/missing (peak RMS={int(peak_rms)} < {int(min_valid_peak)})."
                )
            else:
                print(f"   Recorded cleanly (avg RMS: {int(avg_rms)}, peak RMS: {int(peak_rms)}).")

            while True:
                action = input("   Press [ENTER] to accept, [p] play, [r] re-record: ").strip().lower()
                if action == "p":
                    play_clip(audio, target_path)
                elif action == "r":
                    time.sleep(0.1)
                    avg_rms, peak_rms = record_clip(
                        audio, stream, target_path, RECORD_SECONDS, prompt_text
                    )
                    print(f"   Re-recorded (avg RMS: {int(avg_rms)}, peak RMS: {int(peak_rms)}).")
                else:
                    break

            if peak_rms >= min_valid_peak:
                current += 1
            else:
                keep = input("   Peak was below gate — keep anyway? [y/N]: ").strip().lower()
                if keep == "y":
                    current += 1

        print("\n" + "=" * 65)
        print("Part 2: Personal Hard-Negative Speech & Room Noise (Highly Recommended)")
        print(" - Helps prevent false triggers on 'that tree', 'doctor', 'battery', etc.")
        print("=" * 65)

        neg_prompts = [
            ("neg_confusables_01.wav", "Read aloud: 'That tree near the doctor had a dead battery and data.'"),
            ("neg_conversation_02.wav", "Speak 8s of normal sentences WITHOUT saying the wake word."),
            ("neg_ambient_03.wav", "Stay quiet / type / fan noise for 8s of room background."),
        ]
        for fname, label in neg_prompts:
            cmd = input(f"\nPress [ENTER] to record {fname} (or 'q' to finish): ").strip().lower()
            if cmd == "q":
                break
            neg_path = os.path.join(NEGATIVES_DIR, fname)
            record_clip(audio, stream, neg_path, NEGATIVE_SECONDS, label)

        print("\n" + "=" * 65)
        print("🎉 Sample recording complete!")
        print(f"   Positives: {OUTPUT_DIR}")
        print(f"   Negatives: {NEGATIVES_DIR}")
        print("Next step: python listen_microservice/train_local.py")
        print("=" * 65)
    except KeyboardInterrupt:
        print("\nRecording stopped by user.")
    finally:
        if stream is not None:
            try:
                stream.stop_stream()
                stream.close()
            except Exception:
                pass
        audio.terminate()


if __name__ == "__main__":
    main()
