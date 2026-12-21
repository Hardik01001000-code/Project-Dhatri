"""Brain QThread for non-blocking LLM inference in the PyQt6 GUI.

Runs DhatriEngine in a dedicated background thread with:
- Request-ID-tagged streaming tokens (for progressive ChatView rendering)
- Sentence-by-sentence emission (for pipelined SpeakThread TTS)
- Instant cooperative cancellation (`cancel_current()`) on Escape, Clear, or barge-in
- Thread-safe live config reloading and diagnostics access
"""

from __future__ import annotations

import queue
import re
import threading
import traceback
from typing import Any

from PyQt6.QtCore import QThread, pyqtSignal

from brain.core import DhatriEngine
from brain.sentence_streamer import SentenceStreamer


from gui.threads._import_guard import ML_IMPORT_LOCK, preimport_base_ml


class BrainThread(QThread):
    """Background QThread running DhatriEngine without blocking the GUI."""

    # Legacy signals (kept for compatibility)
    token_ready = pyqtSignal(str)
    sentence_ready = pyqtSignal(str)
    response_complete = pyqtSignal(str)
    error_occurred = pyqtSignal(str)

    # Request-ID-tagged signals (prevents stale cancelled responses leaking into UI)
    request_token = pyqtSignal(int, str)
    request_sentence = pyqtSignal(int, str)
    request_complete = pyqtSignal(int, str)
    request_cancelled = pyqtSignal(int)
    request_error = pyqtSignal(int, str)
    password_required = pyqtSignal(int, dict)
    reminder_due = pyqtSignal(str)
    status_signal = pyqtSignal(str, str)  # (status, detail)

    def __init__(self) -> None:
        super().__init__()
        self._prompt_queue: queue.Queue = queue.Queue()
        self._run_flag = True
        self._state_lock = threading.Lock()
        self._next_req_id = 0
        self._active_req_id = 0
        self._active_cancel_event: threading.Event | None = None
        self.engine: DhatriEngine | None = None
        self._cached_diagnostics: dict[str, Any] = {
            "ollama_available": False,
            "model": "Initializing...",
        }
        self._diag_stop = threading.Event()
        self._diag_thread: threading.Thread | None = None

    def process(self, text: str, *, source: str = "text") -> int:
        """Queue a user prompt for processing and return its monotonic request ID."""
        with self._state_lock:
            self._next_req_id += 1
            req_id = self._next_req_id
        self._prompt_queue.put(("prompt", req_id, text, source))
        return req_id

    def unlock_and_replay(
        self,
        password: str,
        *,
        allow_others: bool | None = None,
        keep_unlocked: bool = False,
    ) -> int:
        """Queue an owner-password unlock (and pending request replay) off the UI thread."""
        with self._state_lock:
            self._next_req_id += 1
            req_id = self._next_req_id
        self._prompt_queue.put(("unlock", req_id, password, allow_others, keep_unlocked))
        return req_id

    def lock_master(self) -> None:
        if self.engine is not None:
            self.engine.lock_master()

    def has_pending_password_challenge(self) -> bool:
        if self.engine is not None:
            return self.engine.has_pending_password_challenge()
        return False

    def cancel_password_challenge(self) -> None:
        if self.engine is not None:
            self.engine.clear_pending_password_challenge()

    def get_identity_status(self) -> dict[str, Any]:
        if self.engine is not None:
            return self.engine.get_identity_status()
        return {"guard_enabled": True, "is_master_authorized": False, "active_label": "Initializing..."}

    def cancel_current(self) -> int:
        """Abort the active stream (if any), drop queued prompts, and return latest req_id."""
        with self._state_lock:
            if self._active_cancel_event is not None:
                self._active_cancel_event.set()
            latest = self._next_req_id

        # Drain any queued pending prompts without touching poison pill
        kept_poison = False
        while True:
            try:
                item = self._prompt_queue.get_nowait()
                if item is None:
                    kept_poison = True
            except queue.Empty:
                break
        if kept_poison:
            self._prompt_queue.put(None)
        return latest

    def reload_config(self) -> None:
        """Reload Brain settings on the running engine safely."""
        if self.engine is not None:
            self.engine.reload_config()

    def get_diagnostics(self) -> dict[str, Any]:
        """Return latest cached Brain diagnostics without blocking the UI thread."""
        with self._state_lock:
            return dict(self._cached_diagnostics)

    def _refresh_diagnostics_cache(self) -> None:
        if self.engine is None:
            return
        try:
            snap = dict(self.engine.get_diagnostics() or {})
        except Exception:
            return
        ollama_ok = bool(snap.get("ollama_available", False))
        model = str(snap.get("model") or "qwen3.5:2b")
        err = str(snap.get("ollama_error") or "").strip()
        with self._state_lock:
            self._cached_diagnostics = snap
        if ollama_ok:
            self.status_signal.emit("online", f"Local Clerk ready ({model})")
        else:
            detail = f"Ollama unavailable ({err})" if err else "Ollama starting / unreachable — Cloud fallback ready"
            self.status_signal.emit("degraded", detail)

    def _diag_poll_loop(self) -> None:
        self._refresh_diagnostics_cache()
        while not self._diag_stop.wait(3.0):
            if not self._run_flag:
                break
            self._refresh_diagnostics_cache()

    def run(self) -> None:
        self.status_signal.emit("loading", "Initializing cognitive engine...")
        try:
            with ML_IMPORT_LOCK:
                preimport_base_ml()
            # DhatriEngine initialization loads SQLite and spawns background Ollama
            # warmup without touching PyTorch/Transformers, so keeping it outside
            # ML_IMPORT_LOCK avoids blocking SpeakThread/ListenThread imports.
            self.engine = DhatriEngine(speak_callback=self._on_reminder_due)
        except Exception as exc:
            msg = f"Failed to initialize Brain Engine: {exc}"
            self.status_signal.emit("error", msg)
            self.error_occurred.emit(msg)
            self.request_error.emit(0, msg)
            print(f"[Brain Thread] FATAL: Engine initialization failed:\n{traceback.format_exc()}")
            return

        self._diag_stop.clear()
        self._diag_thread = threading.Thread(
            target=self._diag_poll_loop,
            daemon=True,
            name="dhatri-brain-diag",
        )
        self._diag_thread.start()
        print("[Brain Thread] Ready and waiting for prompts.")

        while self._run_flag:
            try:
                try:
                    item = self._prompt_queue.get(timeout=0.15)
                except queue.Empty:
                    continue

                if item is None:
                    break

                kind = item[0]
                if kind == "unlock":
                    _, req_id, pw, allow_others, keep_unlocked = item
                    self._process_single_prompt(
                        req_id,
                        "",
                        source="unlock",
                        unlock_payload=(pw, allow_others, keep_unlocked),
                    )
                else:
                    _, req_id, text, source = item
                    self._process_single_prompt(req_id, text, source=source)
            except Exception as exc:
                print(f"[Brain Thread] Unexpected error in main loop: {exc}")
                traceback.print_exc()

        self._diag_stop.set()
        if self._diag_thread is not None and self._diag_thread.is_alive():
            self._diag_thread.join(timeout=1.5)
        if self.engine:
            self.engine.shutdown()
        self.status_signal.emit("offline", "Brain engine stopped.")
        print("[Brain Thread] Shut down.")

    def _process_single_prompt(
        self,
        req_id: int,
        text: str,
        *,
        source: str = "text",
        unlock_payload: tuple[str, bool | None, bool] | None = None,
    ) -> None:
        cancel_event = threading.Event()
        with self._state_lock:
            self._active_req_id = req_id
            self._active_cancel_event = cancel_event

        full_chunks: list[str] = []
        streamer = SentenceStreamer()

        try:
            if unlock_payload is not None:
                pw, allow_others, keep_unlocked = unlock_payload
                response = self.engine.unlock_and_replay(
                    pw,
                    allow_others=allow_others,
                    keep_unlocked=keep_unlocked,
                )
            else:
                response = self.engine.process_input(text, source=source)

            if cancel_event.is_set() or not self._run_flag:
                self.request_cancelled.emit(req_id)
                return

            spoken = (response.spoken_text or "").strip()
            tokens = [
                part.strip() + " "
                for part in re.split(r"(?<=[.!?])\s+", spoken)
                if part.strip()
            ] if spoken else []

            for token in tokens:
                if cancel_event.is_set() or not self._run_flag:
                    self.request_cancelled.emit(req_id)
                    return

                full_chunks.append(token)
                self.token_ready.emit(token)
                self.request_token.emit(req_id, token)

                for sentence in streamer.feed(token):
                    if cancel_event.is_set() or not self._run_flag:
                        self.request_cancelled.emit(req_id)
                        return
                    self.sentence_ready.emit(sentence)
                    self.request_sentence.emit(req_id, sentence)

            if cancel_event.is_set() or not self._run_flag:
                self.request_cancelled.emit(req_id)
                return

            remaining = streamer.flush()
            if remaining:
                self.sentence_ready.emit(remaining)
                self.request_sentence.emit(req_id, remaining)

            full_response = "".join(full_chunks)
            if full_response.strip():
                self.response_complete.emit(full_response)
                self.request_complete.emit(req_id, full_response)
            else:
                msg = "The Brain returned an empty response."
                self.error_occurred.emit(msg)
                self.request_error.emit(req_id, msg)

            if response.route == "PASSWORD_REQUIRED":
                self.password_required.emit(req_id, dict(response.metadata))
        except Exception as exc:
            if cancel_event.is_set():
                self.request_cancelled.emit(req_id)
                return
            error_msg = f"Error processing prompt: {exc}"
            print(f"[Brain Thread] {error_msg}")
            traceback.print_exc()
            self.error_occurred.emit(error_msg)
            self.request_error.emit(req_id, error_msg)
        finally:
            with self._state_lock:
                if self._active_cancel_event is cancel_event:
                    self._active_cancel_event = None

    def _on_reminder_due(self, announcement: str) -> None:
        if self._run_flag and announcement:
            self.reminder_due.emit(announcement)

    def clear_conversation(self) -> None:
        self.cancel_current()
        if self.engine:
            self.engine.clear_conversation()

    def stop(self) -> None:
        self._run_flag = False
        self._diag_stop.set()
        self.cancel_current()
        self._prompt_queue.put(None)
        self.wait(5000)
