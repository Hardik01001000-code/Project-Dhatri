"""Brain QThread for non-blocking LLM inference in the PyQt6 GUI.

Runs DhatriEngine in a dedicated background thread with:
- Request-ID-tagged streaming tokens (for progressive ChatView rendering)
- Sentence-by-sentence emission (for pipelined SpeakThread TTS)
- Instant cooperative cancellation (`cancel_current()`) on Escape, Clear, or barge-in
- Thread-safe live config reloading and diagnostics access
"""

from __future__ import annotations

import queue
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
    reminder_due = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self._prompt_queue: queue.Queue = queue.Queue()
        self._run_flag = True
        self._state_lock = threading.Lock()
        self._next_req_id = 0
        self._active_req_id = 0
        self._active_cancel_event: threading.Event | None = None
        self.engine: DhatriEngine | None = None

    def process(self, text: str) -> int:
        """Queue a user prompt for processing and return its monotonic request ID."""
        with self._state_lock:
            self._next_req_id += 1
            req_id = self._next_req_id
        self._prompt_queue.put((req_id, text))
        return req_id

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
        """Return live Brain diagnostics safely."""
        if self.engine is not None:
            return self.engine.get_diagnostics()
        return {"ollama_available": False, "model": "Initializing..."}

    def run(self) -> None:
        try:
            with ML_IMPORT_LOCK:
                preimport_base_ml()
            # DhatriEngine initialization loads SQLite and spawns background Ollama
            # warmup without touching PyTorch/Transformers, so keeping it outside
            # ML_IMPORT_LOCK avoids blocking SpeakThread/ListenThread imports.
            self.engine = DhatriEngine(speak_callback=self._on_reminder_due)
        except Exception as exc:
            msg = f"Failed to initialize Brain Engine: {exc}"
            self.error_occurred.emit(msg)
            self.request_error.emit(0, msg)
            print(f"[Brain Thread] FATAL: Engine initialization failed:\n{traceback.format_exc()}")
            return

        print("[Brain Thread] Ready and waiting for prompts.")

        while self._run_flag:
            try:
                try:
                    item = self._prompt_queue.get(timeout=0.15)
                except queue.Empty:
                    continue

                if item is None:
                    break

                req_id, text = item
                self._process_single_prompt(req_id, text)
            except Exception as exc:
                print(f"[Brain Thread] Unexpected error in main loop: {exc}")
                traceback.print_exc()

        if self.engine:
            self.engine.shutdown()
        print("[Brain Thread] Shut down.")

    def _process_single_prompt(self, req_id: int, text: str) -> None:
        cancel_event = threading.Event()
        with self._state_lock:
            self._active_req_id = req_id
            self._active_cancel_event = cancel_event

        full_chunks: list[str] = []
        streamer = SentenceStreamer()

        try:
            for token in self.engine.process_prompt_stream(text, cancel_event=cancel_event):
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
        self.cancel_current()
        self._prompt_queue.put(None)
        self.wait(5000)
