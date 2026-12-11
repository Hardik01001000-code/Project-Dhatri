"""Utility to configure and validate Dhatri's default cloned voice."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile

MIN_DURATION_SEC = 2.0
TARGET_SAMPLE_RATE = 24000


def _convert_to_wav(src_path: str, dst_wav: str) -> None:
    ext = Path(src_path).suffix.lower()
    if ext == ".wav":
        data, sr = soundfile.read(src_path, dtype="float32")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        soundfile.write(dst_wav, data, sr, subtype="PCM_16")
        return

    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise RuntimeError(
            f"Converting '{ext}' requires imageio-ffmpeg. Install it or provide a .wav file."
        ) from exc

    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        src_path,
        "-ac",
        "1",
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-sample_fmt",
        "s16",
        dst_wav,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg conversion failed: {res.stderr.strip()}")


def set_default_voice(new_audio_path: str, *, prewarm: bool = False) -> None:
    """Validate, convert to clean mono PCM WAV, and save as `default_voice.wav`."""
    if not os.path.exists(new_audio_path):
        print(f"Error: The file {new_audio_path} does not exist.")
        sys.exit(1)

    valid_extensions = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
    ext = Path(new_audio_path).suffix.lower()
    if ext not in valid_extensions:
        print(f"Warning: Extension '{ext}' may not be supported ({', '.join(sorted(valid_extensions))}).")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    target_path = os.path.join(base_dir, "default_voice.wav")
    tmp_path = target_path + ".tmp.wav"

    print(f"Processing default voice from: {new_audio_path}")
    try:
        _convert_to_wav(new_audio_path, tmp_path)
        data, sr = soundfile.read(tmp_path, dtype="float32")
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        duration = len(data) / float(sr) if sr > 0 else 0.0
        rms = float(np.sqrt(np.mean(data * data))) if data.size else 0.0

        if duration < MIN_DURATION_SEC:
            raise ValueError(
                f"Audio clip is too short ({duration:.2f}s). Provide at least {MIN_DURATION_SEC:.0f}-10s of clear speech."
            )
        if rms < 0.002:
            raise ValueError("Audio clip appears silent or too quiet (RMS < 0.002).")

        shutil.move(tmp_path, target_path)
        print(f"Success! Saved normalized voice ({duration:.1f}s, {sr} Hz) to {target_path}.")

        if prewarm:
            from speak_microservice.tts_engine import TTSEngine

            engine = TTSEngine(preload_voice=target_path)
            engine.get_target_speaker_embedding(target_path)
    except Exception as exc:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        print(f"Error configuring default voice: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python set_default_voice.py <path_to_audio_file> [--prewarm]")
        sys.exit(1)

    set_default_voice(sys.argv[1], prewarm="--prewarm" in sys.argv[2:])
