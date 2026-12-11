"""Interactive CLI for the Dhatri Speak Microservice."""

from __future__ import annotations

import os
import subprocess
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _reexec_in_venv_if_needed() -> None:
    """Re-launch under the repo virtualenv when invoked via system Python."""
    venv_py = os.path.join(PROJECT_ROOT, "venv", "Scripts", "python.exe")
    if (
        os.path.exists(venv_py)
        and os.path.normcase(os.path.abspath(sys.executable))
        != os.path.normcase(os.path.abspath(venv_py))
    ):
        try:
            import melo  # noqa: F401
        except ImportError:
            print("[Dhatri Speak] Relaunching CLI using virtual environment...")
            sys.exit(subprocess.call([venv_py, os.path.abspath(__file__), *sys.argv[1:]]))


_reexec_in_venv_if_needed()

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from speak_microservice.audio_post import GaplessAudioPlayer  # noqa: E402
from speak_microservice.text_normalizer import normalize_for_speech  # noqa: E402
from speak_microservice.tts_engine import TTSEngine  # noqa: E402


def main() -> None:
    print("==================================================")
    print("      Speak Microservice - Voice Generator        ")
    print("==================================================")
    print("Initializing TTS Engine... (Loading weights & warming cache)")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    default_voice_path = os.path.join(base_dir, "default_voice.wav")
    if not os.path.exists(default_voice_path):
        fallback = os.path.join(base_dir, "test_reference.wav")
        if os.path.exists(fallback):
            default_voice_path = fallback
        else:
            print(f"\nError: default_voice.wav not found at {default_voice_path}.")
            print("Please run set_default_voice.py or ensure the default voice file exists.")
            sys.exit(1)

    engine = TTSEngine(preload_voice=default_voice_path)
    player = GaplessAudioPlayer(maxsize=8)
    player.start()

    print(f"\nEngine ready! Voice: '{os.path.basename(default_voice_path)}' | Mode: {engine.get_diagnostics()['clone_mode']}")
    print("Type your text and hit Enter to generate speech.")
    print("Type 'exit' or 'quit' to stop.")

    try:
        while True:
            try:
                print("\n" + "-" * 50)
                text_input = input("Enter text: ").strip()
                if not text_input:
                    continue
                if text_input.lower() in ("exit", "quit"):
                    print("Exiting...")
                    break

                cleaned = normalize_for_speech(text_input)
                if not cleaned:
                    print("(Nothing speakable after text normalization)")
                    continue

                gen_id = player.generation
                for sample_rate, audio_chunk in engine.generate_stream(
                    cleaned, default_voice_path, normalize=False
                ):
                    player.enqueue(sample_rate, audio_chunk, gen_id)
                player.wait_until_idle()
                diag = engine.get_diagnostics()
                print(
                    f"[Speak] {diag['active_mode']} @ {diag['active_sample_rate']} Hz | "
                    f"last chunk {diag['last_latency_ms']:.1f} ms (RTF {diag['last_rtf']})"
                )
            except KeyboardInterrupt:
                player.interrupt()
                print("\nExiting...")
                break
            except Exception as exc:
                print(f"\nAn error occurred during generation: {exc}")
    finally:
        player.stop()


if __name__ == "__main__":
    main()
