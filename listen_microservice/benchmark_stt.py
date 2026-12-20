"""Offline STT benchmark harness measuring latency, VRAM delta, and transcript output."""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from typing import List, Sequence

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

from listen_microservice.transcriber import Transcriber  # noqa: E402

DEFAULT_WAV = os.path.join(PROJECT_ROOT, "speak_microservice", "default_voice.wav")


def _load_pcm16_16k(path: str, max_sec: float = 4.0) -> List[bytes]:
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav[:, 0]
    if sr != 16000:
        import soxr

        wav = soxr.resample(wav, sr, 16000)
    limit = int(16000 * max_sec)
    clip = np.clip(wav[:limit] * 32767.0, -32768, 32767).astype(np.int16)
    return [clip.tobytes()]


def _get_vram_used_mb() -> int:
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        return int(pynvml.nvmlDeviceGetMemoryInfo(handle).used // (1024 * 1024))
    except Exception:
        return 0


def run_benchmark(
    wav_path: str,
    profiles: Sequence[str],
    languages: Sequence[str],
    compare_timestamps: bool = False,
) -> None:
    chunks = _load_pcm16_16k(wav_path)
    ts_modes = (True, False) if compare_timestamps else (True,)
    print(f"Benchmark audio: {wav_path} (langs={','.join(languages)})")
    for profile in profiles:
        for without_ts in ts_modes:
            gc.collect()
            v_before = _get_vram_used_mb()
            tr = Transcriber(
                stt_profile=profile,
                stt_languages=languages,
                stt_slang_hotwords_enabled=True,
                stt_without_timestamps=without_ts,
            )
            t0 = time.perf_counter()
            tr._load_model_worker()
            load_s = time.perf_counter() - t0

            t1 = time.perf_counter()
            _txt_cold, _err_cold = tr.start_transcription(chunks).result(timeout=30.0)
            cold_s = time.perf_counter() - t1

            t2 = time.perf_counter()
            txt_warm, err_warm = tr.start_transcription(chunks).result(timeout=30.0)
            warm_s = time.perf_counter() - t2

            v_peak = _get_vram_used_mb()
            print(
                f"PROFILE={profile:<12} no_ts={str(without_ts):<5} "
                f"model={tr.active_model_size:<14} dev={tr.active_device:<4} "
                f"load={load_s:.2f}s cold={cold_s:.2f}s warm={warm_s:.2f}s "
                f"delta_vram={v_peak - v_before}MB peak={v_peak}MB "
                f"lang={tr.last_detected_language} err={err_warm} text={txt_warm!r}"
            )
            tr.shutdown()
            del tr
            gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Dhatri offline STT profiles.")
    parser.add_argument("--wav", default=DEFAULT_WAV, help="Path to input WAV clip")
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=["balanced_gpu", "turbo_gpu", "auto"],
        help="STT profiles to benchmark",
    )
    parser.add_argument(
        "--languages",
        default="en,te",
        help="Comma-separated language codes (e.g. en,te or en,te,hi)",
    )
    parser.add_argument(
        "--compare-timestamps",
        action="store_true",
        help="Benchmark both without_timestamps=True and False",
    )
    args = parser.parse_args()
    langs = [x.strip() for x in args.languages.split(",") if x.strip()]
    run_benchmark(args.wav, args.profiles, langs, compare_timestamps=args.compare_timestamps)


if __name__ == "__main__":
    main()
