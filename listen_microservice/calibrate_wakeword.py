"""Interactive wake-word & microphone diagnostic tool matching runtime conditioning."""

from __future__ import annotations

import json
import os
import sys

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
    AudioConditioner,
    WakeWordDetector,
    compute_rms,
)

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

CONFIG_PATH = os.path.join(PROJECT_DIR, "config.json")
SAMPLE_RATE = 16000
CHUNK_SIZE = 1280  # 80ms


def _load_audio_config() -> dict:
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
                return json.load(fh).get("audio", {})
        except Exception:
            pass
    return {}


def main() -> None:
    print("=" * 65)
    print("        DHATRI WAKE WORD CALIBRATION & DIAGNOSTIC TOOL       ")
    print("=" * 65)

    audio_cfg = _load_audio_config()
    model_spec = audio_cfg.get("wake_word_model") or "dhatri.onnx"
    threshold = float(audio_cfg.get("wake_word_threshold", 0.30))
    vad_threshold = float(audio_cfg.get("wake_word_vad_threshold", 0.0))
    patience = int(audio_cfg.get("wake_word_patience", 2))

    print(f"\n[1] Loading wake word detector ({model_spec}, vad={vad_threshold}, patience={patience})...")
    detector = WakeWordDetector(
        model_spec=model_spec,
        models_dir=os.path.join(BASE_DIR, "models"),
        threshold=threshold,
        vad_threshold=vad_threshold,
        patience_frames=patience,
        cooldown_sec=1.0,
        phantom_auto_raise=False,
    )
    if detector.init_warning:
        print(f"[WARNING] {detector.init_warning}")
    conditioner = AudioConditioner(sample_rate=SAMPLE_RATE, enabled=True)

    audio = pyaudio.PyAudio()
    dev_index, dev_name, _, warn = resolve_input_device(
        audio,
        requested_index=audio_cfg.get("input_device_index"),
        requested_name=audio_cfg.get("input_device_name"),
        requested_host_api=audio_cfg.get("input_device_host_api"),
    )
    if warn:
        print(f"    [Notice] {warn}")

    devices = list_input_devices(audio)
    print(f"\n[2] Microphone Device: [{dev_index}] {dev_name}")
    print("    Available input devices:")
    for dev in devices:
        tags = []
        if dev["index"] == dev_index:
            tags.append("ACTIVE")
        if dev["is_virtual"]:
            tags.append("Virtual")
        suffix = f" <== {', '.join(tags)}" if tags else ""
        print(f"      [{dev['index']}] {dev['name']}{suffix}")

    choice = input(f"\n    Press [ENTER] to use [{dev_index}], or enter number to change: ").strip()
    if choice.isdigit():
        chosen = [d for d in devices if d["index"] == int(choice)]
        if chosen:
            dev_index = chosen[0]["index"]
            dev_name = chosen[0]["name"]
            print(f"    Switched to [{dev_index}] {dev_name}")

    stream = None
    try:
        stream = audio.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=SAMPLE_RATE,
            input=True,
            input_device_index=dev_index,
            frames_per_buffer=CHUNK_SIZE,
        )
    except Exception as exc:
        print(f"[ERROR] Failed to open microphone: {exc}")
        audio.terminate()
        return

    # Discard initial 240ms settling frames and inspect startup noise
    for _ in range(3):
        stream.read(CHUNK_SIZE, exception_on_overflow=False)
    test_chunk = stream.read(CHUNK_SIZE, exception_on_overflow=False)
    test_np = conditioner.process(np.frombuffer(test_chunk, dtype=np.int16))
    test_rms = compute_rms(test_np)
    if float(np.std(test_np.astype(np.float32))) == 0.0:
        print("\n    ⚠️  WARNING: Microphone returned pure flatline silence (0 variance).")
        print("    Check that a physical mic is selected and unmuted in Windows.")
    else:
        print(f"    Initial conditioned microphone RMS: {int(test_rms)}. Microphone is active!")

    print("\n" + "-" * 65)
    print("    Instructions:")
    print(f"    - Speak '{detector.active_model_display}' naturally into your mic.")
    print("    - Also speak normal unrelated words ('doctor', 'that tree', 'battery') to test false triggers.")
    print("    - Press Ctrl+C at any time to exit and view diagnostic summary.\n")
    print("-" * 65)

    peak_score = 0.0
    trigger_count = 0
    rms_history = []

    try:
        while True:
            chunk = stream.read(CHUNK_SIZE, exception_on_overflow=False)
            raw_np = np.frombuffer(chunk, dtype=np.int16)
            cond_np = conditioner.process(raw_np)
            rms = compute_rms(cond_np)
            rms_history.append(rms)

            hit = detector.feed_chunk(cond_np, debug_log=False)
            buf = detector.oww.prediction_buffer.get(detector.active_model_name)
            score = float(buf[-1]) if buf else 0.0

            if score > peak_score:
                peak_score = score

            bar_len = 25
            filled = min(bar_len, max(0, int(score * bar_len)))
            bar = "#" * filled + "-" * (bar_len - filled)
            vol_status = "Quiet" if rms < 150 else ("Good" if rms < 3500 else "Loud")

            status = ""
            if hit is not None:
                trigger_count += 1
                status = f">>> TRIGGERED #{trigger_count}! <<<"
            elif score >= threshold * 0.5:
                status = "Close match..."

            sys.stdout.write(
                f"\rScore: {score:.2f} [{bar}] RMS: {int(rms):4d} ({vol_status:5s}) {status:24s}"
            )
            sys.stdout.flush()

    except KeyboardInterrupt:
        print("\n\n" + "=" * 65)
        print("                  DIAGNOSTIC SUMMARY                   ")
        print("=" * 65)
        med_rms = float(np.median(rms_history)) if rms_history else 0.0
        print(f"* Active Model                   : {detector.active_model_display}")
        print(f"* Peak Confidence Score Recorded : {peak_score:.2f}")
        print(f"* Total Confirmed Triggers       : {trigger_count}")
        print(f"* Median Ambient Conditioned RMS : {int(med_rms)}")

        if peak_score < 0.15:
            print("\n[!] Low Confidence:")
            print("   Check mic volume in Windows Sound settings or record clean samples via record_samples.py.")
        elif peak_score < threshold:
            print(f"\n[!] Borderline Match (Peak: {peak_score:.2f} < {threshold:.2f}):")
            print(f"   Try setting threshold in Settings to {max(0.15, peak_score - 0.03):.2f} or retrain.")
        else:
            print(f"\n[OK] Peak Score: {peak_score:.2f} (Threshold: {threshold:.2f})")
        print("=" * 65)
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
