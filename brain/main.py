"""Brain microservice service entrypoint (FastAPI HTTP + Standalone Brain/Speak CLI)."""

from __future__ import annotations

import argparse
import dataclasses
import getpass
import os
import queue
import sys
import threading
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from brain.config import load_config  # noqa: E402
from brain.core import DhatriEngine  # noqa: E402
from brain.google_sync import GoogleSyncClient  # noqa: E402
from brain.master_guard import hash_password  # noqa: E402
from brain.router import BrainResponse, redact_guard_command  # noqa: E402


class ProcessRequest(BaseModel):
    """Unified payload accepted from GUI, listen, vision, or HTTP clients."""

    text: str = ""
    source: str = "text"
    image_b64: str | None = None
    visual_context: dict[str, Any] | str | None = None


class ListenInputRequest(BaseModel):
    """Transcribed text payload emitted by `listen_microservice`."""

    text: str


class VisionInputRequest(BaseModel):
    """Image payload and/or extracted scene metadata from `vision_microservice`."""

    text: str = "What do you see?"
    image_b64: str | None = None
    visual_context: dict[str, Any] | str | None = None


class ConfirmRequest(BaseModel):
    """Explicit user reply resolving a PrivacyFirewall confirmation prompt."""

    decision: str


class UnlockRequest(BaseModel):
    """Owner password unlock payload (optionally replaying a pending challenge)."""

    password: str = ""
    pin: str = ""
    allow_others: bool | None = None
    keep_unlocked: bool = False
    replay_pending: bool = True


def _response_to_dict(resp: BrainResponse) -> dict[str, Any]:
    return dataclasses.asdict(resp)


def _master_forbidden_response(engine: DhatriEngine) -> JSONResponse | None:
    verdict = engine.master_guard.evaluate()
    if verdict.is_master_authorized:
        return None
    return JSONResponse(
        status_code=403,
        content={
            "error": "master_authorization_required",
            "presence_state": verdict.state,
            "active_label": verdict.active_label,
            "detail": (
                f"Confidential data requires {engine.config.master_name} to be "
                "verified alone or unlocked with the owner password."
            ),
        },
    )


def create_app(engine: DhatriEngine | None = None) -> FastAPI:
    """Create the Brain FastAPI application matching Dhatri's microservice pattern."""
    state: dict[str, DhatriEngine | None] = {"engine": engine}
    owns_engine = engine is None

    def _get_engine() -> DhatriEngine:
        if state["engine"] is None:
            state["engine"] = DhatriEngine()
        return state["engine"]

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        _get_engine()
        try:
            yield
        finally:
            if owns_engine and state["engine"] is not None:
                state["engine"].shutdown()
                state["engine"] = None

    app = FastAPI(title="Project Dhatri Brain Microservice", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return _get_engine().get_diagnostics()

    @app.post("/process")
    def process(req: ProcessRequest) -> dict[str, Any]:
        res = _get_engine().process_input(
            req.text,
            source=req.source,
            image_b64=req.image_b64,
            visual_context=req.visual_context,
        )
        return _response_to_dict(res)

    @app.post("/listen")
    def listen_input(req: ListenInputRequest) -> dict[str, Any]:
        res = _get_engine().process_input(req.text, source="listen")
        return _response_to_dict(res)

    @app.post("/vision")
    def vision_input(req: VisionInputRequest) -> dict[str, Any]:
        res = _get_engine().process_input(
            req.text,
            source="vision",
            image_b64=req.image_b64,
            visual_context=req.visual_context,
        )
        return _response_to_dict(res)

    @app.post("/confirm")
    def confirm(req: ConfirmRequest) -> dict[str, Any]:
        res = _get_engine().process_input(req.decision, source="text")
        return _response_to_dict(res)

    @app.get("/identity")
    def identity_status() -> dict[str, Any]:
        return _get_engine().get_identity_status()

    @app.post("/unlock")
    def unlock(req: UnlockRequest) -> JSONResponse:
        eng = _get_engine()
        secret = req.password or req.pin
        if not req.replay_pending:
            eng.clear_pending_password_challenge()
        res = eng.unlock_and_replay(
            secret,
            allow_others=req.allow_others,
            keep_unlocked=req.keep_unlocked,
        )
        status_info = eng.get_identity_status()
        if res.route == "PASSWORD_LOCKED_OUT":
            return JSONResponse(
                status_code=429,
                content={"unlocked": False, "status": status_info, "response": _response_to_dict(res)},
            )
        if res.route in ("PASSWORD_INVALID", "PASSWORD_NOT_CONFIGURED"):
            return JSONResponse(
                status_code=401,
                content={"unlocked": False, "status": status_info, "response": _response_to_dict(res)},
            )
        return JSONResponse(
            status_code=200,
            content={"unlocked": True, "status": status_info, "response": _response_to_dict(res)},
        )

    @app.post("/lock")
    def lock() -> dict[str, Any]:
        eng = _get_engine()
        eng.lock_master()
        return {"locked": True, "status": eng.get_identity_status()}

    @app.get("/reminders")
    def list_reminders(status: str | None = None) -> Any:
        eng = _get_engine()
        denied = _master_forbidden_response(eng)
        if denied is not None:
            return denied
        return {"reminders": eng.db.list_reminders(status=status)}

    @app.get("/facts")
    def list_facts() -> Any:
        eng = _get_engine()
        denied = _master_forbidden_response(eng)
        if denied is not None:
            return denied
        return {"facts": eng.db.list_facts()}

    @app.post("/inbox/scan")
    def scan_inbox() -> Any:
        eng = _get_engine()
        denied = _master_forbidden_response(eng)
        if denied is not None:
            return denied
        processed = eng.ingestion.scan_existing()
        return {"processed": processed}

    return app


app = create_app()


def _audio_player_thread(q: queue.Queue) -> None:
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


def _run_cli() -> None:
    print("=" * 60)
    print("     Project Dhatri - Split-Brain + Speak CLI")
    print("=" * 60)

    speak_dir = os.path.join(PROJECT_ROOT, "speak_microservice")
    if speak_dir not in sys.path:
        sys.path.insert(0, speak_dir)

    default_voice_path = os.path.join(speak_dir, "default_voice.wav")
    if not os.path.exists(default_voice_path):
        fallback_voice = os.path.join(speak_dir, "test_reference.wav")
        if os.path.exists(fallback_voice):
            default_voice_path = fallback_voice

    tts_engine = None
    try:
        from speak_microservice.tts_engine import TTSEngine

        tts_engine = TTSEngine(preload_voice=default_voice_path)
        print("[Speak Microservice] TTS Engine ready.")
    except Exception as exc:
        print(f"[Speak Microservice] Warning: TTS unavailable ({exc}).")

    audio_queue: queue.Queue = queue.Queue(maxsize=8)
    player = threading.Thread(target=_audio_player_thread, args=(audio_queue,), daemon=True)
    player.start()

    def _speak_text(text: str) -> None:
        if not tts_engine or not text:
            return
        try:
            for sample_rate, audio_chunk in tts_engine.generate_stream(
                text, default_voice_path
            ):
                audio_queue.put((sample_rate, audio_chunk))
            audio_queue.join()
        except Exception as exc:
            print(f"[Speak Microservice] Playback error: {exc}")

    brain_engine = DhatriEngine(speak_callback=_speak_text)
    print(
        "\n[Brain Microservice] Ready! Prefixes: /remind, /save, /local, /ask, "
        "/unlock, /lock, /whoami | 'exit' to quit.\n"
    )

    try:
        while True:
            try:
                user_input = input("You > ").strip()
                if not user_input:
                    continue
                if user_input.lower() in ("exit", "quit"):
                    print("Exiting...")
                    break
                display_input = redact_guard_command(user_input)
                if display_input != user_input:
                    print(f"You > {display_input}")
                res = brain_engine.process_input(user_input, source="text")
                print(f"Brain [{res.route}] > {res.spoken_text}")
                _speak_text(res.spoken_text)

                if res.route == "PASSWORD_REQUIRED" and brain_engine.has_pending_password_challenge():
                    others = bool(res.metadata.get("others_present"))
                    pw = getpass.getpass("Owner Password (hidden, Enter to cancel) > ")
                    if not pw:
                        brain_engine.clear_pending_password_challenge()
                        print("Brain [PASSWORD_CANCELLED] > Cancelled. Confidential info remains locked.")
                    else:
                        keep = False
                        if others:
                            ans = input("Allow follow-ups for 2 min with others present? [y/N] > ").strip().lower()
                            keep = ans in ("y", "yes")
                        replay_res = brain_engine.unlock_and_replay(
                            pw, allow_others=others, keep_unlocked=keep
                        )
                        print(f"Brain [{replay_res.route}] > {replay_res.spoken_text}")
                        _speak_text(replay_res.spoken_text)
            except KeyboardInterrupt:
                print("\nExiting...")
                break
            except Exception as exc:
                print(f"Error: {exc}")
    finally:
        brain_engine.shutdown()
        audio_queue.put(None)
        player.join(timeout=3)


def _configure_master_password_cli() -> None:
    from config_manager import config as shared_config

    pw1 = getpass.getpass("Enter new Owner Password (hidden) > ")
    pw2 = getpass.getpass("Confirm new Owner Password (hidden) > ")
    if pw1 != pw2:
        print("[Master Guard] Passwords did not match. Nothing saved.")
        return
    try:
        encoded = hash_password(pw1)
    except ValueError as exc:
        print(f"[Master Guard] {exc}")
        return
    shared_config.set("brain", "master_password_hash", encoded)
    print("[Master Guard] Owner password hash saved securely to config.json.")


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Project Dhatri Brain Microservice")
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Run the Brain FastAPI microservice instead of interactive CLI.",
    )
    parser.add_argument(
        "--google-auth",
        action="store_true",
        help="Run one-time Google Calendar/Tasks OAuth flow and save token.json.",
    )
    parser.add_argument(
        "--set-master-password",
        action="store_true",
        help="Set or update the salted PBKDF2 Owner Password hash in config.json.",
    )
    parser.add_argument("--host", default=cfg.service_host)
    parser.add_argument("--port", type=int, default=cfg.service_port)
    args = parser.parse_args(argv)

    if args.set_master_password:
        _configure_master_password_cli()
        return

    if args.google_auth:
        sync = GoogleSyncClient(cfg, allow_interactive_auth=True)
        if sync.authorize_interactive():
            print(f"[Google Sync] Authorized successfully. Token saved to: {cfg.token_path}")
        else:
            print(f"[Google Sync] Authorization failed: {sync.last_error or 'unknown error'}")
        return

    if args.serve:
        import uvicorn

        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    else:
        _run_cli()


if __name__ == "__main__":
    main()
