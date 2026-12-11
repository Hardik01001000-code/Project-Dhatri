"""End-to-end verification and latency benchmark for the Speak Microservice."""

from __future__ import annotations

import os
import sys
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from speak_microservice.tts_engine import TTSEngine  # noqa: E402


def test_tts() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ref_audio_path = os.path.join(base_dir, "test_reference.wav")
    out_dir = os.path.join(base_dir, "output")
    os.makedirs(out_dir, exist_ok=True)
    output_path = os.path.join(out_dir, "test_output.wav")

    print("Initializing TTS Engine...")
    t0 = time.perf_counter()
    engine = TTSEngine(preload_voice=ref_audio_path if os.path.exists(ref_audio_path) else None)
    print(f"Engine initialized in {time.perf_counter() - t0:.2f}s")

    if not os.path.exists(ref_audio_path):
        print("Generating reference audio...")
        long_ref_text = (
            "This is a reference voice for testing voice cloning. "
            "We need enough clear speech for OpenVoice to extract speaker characteristics cleanly."
        )
        engine.melo_tts.tts_to_file(long_ref_text, engine.default_spkr, ref_audio_path, quiet=True)

    sample_text = (
        "Hey Hardik, I'm Dhatri! Don't worry — the API v2.5 and GPU tests are running at 100%."
    )
    print("Generating speech stream...")
    ts = time.perf_counter()
    sr, audio = engine.generate(sample_text, ref_audio_path, output_path=None)
    elapsed_ms = (time.perf_counter() - ts) * 1000.0
    dur = len(audio) / float(sr)
    print(
        f"Synthesized {dur:.2f}s @ {sr} Hz in {elapsed_ms:.1f}ms "
        f"(RTF={elapsed_ms / 1000.0 / max(1e-3, dur):.3f}, mode={engine.get_diagnostics()['active_mode']})"
    )

    engine.generate(sample_text, ref_audio_path, output_path=output_path)
    print(f"Success! Output saved to {output_path}")


if __name__ == "__main__":
    test_tts()
