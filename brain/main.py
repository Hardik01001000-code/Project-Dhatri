"""Standalone Brain + Speak CLI for testing and development.

Run: python -m brain
  or: python brain/main.py
"""

from __future__ import annotations

import os
import queue
import sys
import threading

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from brain.core import DhatriEngine  # noqa: E402
from brain.sentence_streamer import stream_sentences  # noqa: E402


def audio_player_thread(q: queue.Queue) -> None:
    """Background worker thread that plays synthesized audio chunks sequentially."""
    try:
        import sounddevice as sd
    except ImportError:
        print("[Speak Microservice] Error: sounddevice library not installed.")
        return

    while True:
        item = q.get()
        if item is None:
            q.task_done()
            break
        sample_rate, chunk = item
        try:
            sd.play(chunk, sample_rate)
            sd.wait()
        except Exception as exc:
            print(f"[Speak Microservice] Playback error: {exc}")
        q.task_done()


def _init_tts_engine(project_root: str):
    speak_dir = os.path.join(project_root, "speak_microservice")
    if speak_dir not in sys.path:
        sys.path.insert(0, speak_dir)

    default_voice_path = os.path.join(speak_dir, "default_voice.wav")
    if not os.path.exists(default_voice_path):
        fallback_voice = os.path.join(speak_dir, "test_reference.wav")
        if os.path.exists(fallback_voice):
            import shutil

            shutil.copyfile(fallback_voice, default_voice_path)

    try:
        from speak_microservice.tts_engine import TTSEngine

        tts_engine = TTSEngine(preload_voice=default_voice_path)
        print("[Speak Microservice] TTS Engine ready with cloned voice.")
        return tts_engine, default_voice_path
    except Exception as exc:
        print(f"[Speak Microservice] Warning: TTS Engine could not be started ({exc}).")
        return None, default_voice_path


def _print_diag(engine: DhatriEngine) -> None:
    diag = engine.get_diagnostics()
    mem = diag.get("memory_stats", {})
    print(f"  Model: {diag['model']} (configured={diag['configured_model']}, profile={diag['resource_profile']})")
    print(f"  Ollama: {'Connected' if diag['ollama_available'] else 'NOT AVAILABLE'}")
    print(
        f"  VRAM: free={diag.get('vram_free_mb')}MB/{diag.get('vram_total_mb')}MB | "
        f"Ollama VRAM={diag.get('ollama_vram_mb')}MB | RAM offload={diag.get('ollama_ram_mb')}MB"
    )
    print(
        f"  Memory: window={diag.get('active_session_turns', 0)} msgs | "
        f"episodic={mem.get('episodic_memory_count', 0)} | learnings={diag.get('learnings_count', 0)}"
    )


def main() -> None:
    print("=" * 60)
    print("       Project Dhatri — Brain + Speak Microservices")
    print("=" * 60)
    print("Initializing Brain Engine...")

    engine = DhatriEngine()
    _print_diag(engine)

    tts_engine, default_voice_path = _init_tts_engine(PROJECT_ROOT)
    audio_queue: queue.Queue = queue.Queue(maxsize=4)
    player = threading.Thread(target=audio_player_thread, args=(audio_queue,), daemon=True)
    player.start()

    print("\n[Brain] Ready!")
    print("Commands: 'exit'/'quit', 'clear' (session), 'forget' (episodic), 'diag' (telemetry).\n")

    while True:
        try:
            user_input = input("You > ").strip()
            if not user_input:
                continue

            cmd = user_input.lower()
            if cmd in ("exit", "quit"):
                print("Exiting...")
                break
            if cmd == "clear":
                engine.clear_conversation()
                print("[Brain] Conversation session cleared (long-term memory preserved).")
                continue
            if cmd == "forget":
                removed = engine.memory.clear_episodic_memory()
                print(f"[Brain] Cleared {removed} episodic memories.")
                continue
            if cmd == "diag":
                _print_diag(engine)
                continue

            print("Dhatri > ", end="", flush=True)
            full_response = ""
            for sentence in stream_sentences(engine.process_prompt_stream(user_input)):
                prefix = "" if not full_response else " "
                print(f"{prefix}{sentence}", end="", flush=True)
                full_response += sentence + " "

                if tts_engine and sentence.strip():
                    try:
                        for sample_rate, audio_chunk in tts_engine.generate_stream(
                            sentence, default_voice_path
                        ):
                            audio_queue.put((sample_rate, audio_chunk))
                    except Exception as exc:
                        print(f"\n[Speak Microservice] TTS error: {exc}")

            print()
            if tts_engine:
                audio_queue.join()

        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as exc:
            print(f"Error: {exc}")

    engine.shutdown()
    audio_queue.put(None)
    player.join(timeout=3)


if __name__ == "__main__":
    main()
