"""Supervisor QThread hosting and auto-restarting the listen microservice worker."""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, Optional

from PyQt6.QtCore import QThread, pyqtSignal

from config_manager import config


from gui.threads._import_guard import ML_IMPORT_LOCK, preimport_base_ml


class ListenThread(QThread):
    """Supervises listen_worker, restarts on crashes, and forwards GUI signals."""

    state_signal = pyqtSignal(str)
    text_signal = pyqtSignal(str)
    rms_signal = pyqtSignal(float)
    error_signal = pyqtSignal(str)
    warn_signal = pyqtSignal(str)
    missed_signal = pyqtSignal()
    diag_signal = pyqtSignal(dict)
    status_signal = pyqtSignal(str, str)  # (status, detail)

    def __init__(
        self,
        input_device_index: Optional[int] = None,
        wake_word_threshold: Optional[float] = None,
        silence_threshold: Optional[float] = None,
        min_speech_rms: Optional[float] = None,
    ) -> None:
        super().__init__()
        self.shutdown_event = threading.Event()
        self.mute_event = threading.Event()  # Acoustic echo suppression during TTS
        self.manual_trigger_event = threading.Event()  # Push-to-Talk instant capture
        self.follow_up_event = threading.Event()  # Post-reply follow-up listening window
        self.state_queue: queue.Queue = queue.Queue()
        self.latest_diagnostics: Dict[str, Any] = {}

        # Load core parameters (explicit overrides take precedence over config.json)
        self.input_device_index = (
            input_device_index
            if input_device_index is not None
            else config.get("audio", "input_device_index")
        )
        self.wake_word_threshold = (
            wake_word_threshold
            if wake_word_threshold is not None
            else config.get("audio", "wake_word_threshold", 0.3)
        )
        self.silence_threshold = (
            silence_threshold
            if silence_threshold is not None
            else config.get("audio", "silence_threshold", 1.4)
        )
        self.min_speech_rms = (
            min_speech_rms
            if min_speech_rms is not None
            else config.get("audio", "min_speech_rms", 120.0)
        )

        self.worker_options: Dict[str, Any] = {
            "input_device_name": config.get("audio", "input_device_name"),
            "input_device_host_api": config.get("audio", "input_device_host_api"),
            "enable_dc_blocker": config.get("audio", "enable_dc_blocker", True),
            "wake_word_model": config.get("audio", "wake_word_model", "dhatri.onnx"),
            "wake_word_verifier_path": config.get("audio", "wake_word_verifier_path"),
            "wake_word_vad_threshold": config.get("audio", "wake_word_vad_threshold", 0.25),
            "wake_word_patience": config.get("audio", "wake_word_patience", 2),
            "wake_word_cooldown_sec": config.get("audio", "wake_word_cooldown_sec", 1.5),
            "phantom_trigger_auto_raise": config.get(
                "audio", "phantom_trigger_auto_raise", True
            ),
            "barge_in_enabled": config.get("audio", "barge_in_enabled", False),
            "follow_up_window_sec": config.get("audio", "follow_up_window_sec", 4.5),
            "manual_trigger_event": self.manual_trigger_event,
            "follow_up_event": self.follow_up_event,
            "max_stream_reconnect_attempts": config.get(
                "audio", "max_stream_reconnect_attempts", 10
            ),
            "transcription_timeout_sec": config.get(
                "audio", "transcription_timeout_sec", 10.0
            ),
            "stt_profile": config.get("audio", "stt_profile", "auto"),
            "stt_languages": config.get("audio", "stt_languages", ["en", "te"]),
            "stt_device": config.get("audio", "stt_device", "auto"),
            "stt_compute_type": config.get("audio", "stt_compute_type", "int8"),
            "stt_vram_min_turbo_mb": config.get("audio", "stt_vram_min_turbo_mb", 1900),
            "stt_vram_min_small_mb": config.get("audio", "stt_vram_min_small_mb", 850),
            "stt_multilingual_per_segment": config.get(
                "audio", "stt_multilingual_per_segment", True
            ),
            "stt_without_timestamps": config.get(
                "audio", "stt_without_timestamps", True
            ),
            "stt_slang_hotwords_enabled": config.get(
                "audio", "stt_slang_hotwords_enabled", True
            ),
            "stt_custom_hotwords": config.get("audio", "stt_custom_hotwords", []),
            "adaptive_noise_floor": config.get("audio", "adaptive_noise_floor", True),
            "noise_floor_window_chunks": config.get(
                "audio", "noise_floor_window_chunks", 100
            ),
        }

        self.max_restarts = max(0, int(config.get("audio", "worker_max_restarts", 3)))
        self.restart_window_sec = max(
            10.0, float(config.get("audio", "worker_restart_window_sec", 60.0))
        )
        self._fatal_mic_error = False

    def set_echo_mute(self, muted: bool) -> None:
        """
        Temporarily gate microphone wake-word detection while Dhatri speaks.

        Prevents speaker audio from bleeding into the mic unless barge-in is enabled.
        """
        if muted:
            self.follow_up_event.clear()
            self.mute_event.set()
        else:
            self.mute_event.clear()

    def trigger_listen(self) -> None:
        """Trigger immediate Push-to-Talk speech capture without waiting for wake word."""
        self.follow_up_event.clear()
        self.manual_trigger_event.set()

    def trigger_follow_up(self) -> None:
        """Open a quiet post-reply follow-up listening window without wake word."""
        if not self.mute_event.is_set() and not self.shutdown_event.is_set():
            self.follow_up_event.set()

    def _spawn_worker(self, listen_worker_fn: Any) -> threading.Thread:
        self._fatal_mic_error = False
        thread = threading.Thread(
            target=listen_worker_fn,
            args=(
                self.shutdown_event,
                self.state_queue,
                self.mute_event,
                self.input_device_index,
                self.wake_word_threshold,
                self.silence_threshold,
                self.min_speech_rms,
            ),
            kwargs=self.worker_options,
            daemon=True,
            name="dhatri-listen-worker",
        )
        thread.start()
        return thread

    def _drain_queue(self) -> None:
        while True:
            try:
                msg = self.state_queue.get_nowait()
            except queue.Empty:
                break
            self._dispatch_message(msg)

    def _dispatch_message(self, msg: Dict[str, Any]) -> None:
        msg_type = msg.get("type")
        val = msg.get("value")
        if msg_type == "STATE":
            state_str = str(val)
            upper = state_str.upper()
            if upper == "MIC_ERROR":
                self._fatal_mic_error = True
                self.status_signal.emit("error", "Microphone unavailable or failed.")
            elif upper == "STT_LOADING":
                self.status_signal.emit("loading", "Warming up speech recognition model...")
            elif upper == "RECOVERING":
                self.status_signal.emit("loading", "Reconnecting microphone stream...")
            elif upper in ("WAKEWORD", "RECORDING", "FOLLOW_UP", "PROCESSING"):
                self.status_signal.emit("online", f"Microphone armed ({upper.lower()}).")
            elif upper == "STANDBY":
                self.status_signal.emit("offline", "Microphone paused.")
            self.state_signal.emit(state_str)
        elif msg_type == "TEXT":
            self.text_signal.emit(str(val))
        elif msg_type == "RMS":
            self.rms_signal.emit(float(val))
        elif msg_type == "ERROR":
            self.error_signal.emit(str(val))
        elif msg_type == "WARN":
            self.warn_signal.emit(str(val))
        elif msg_type == "MISSED":
            self.missed_signal.emit()
        elif msg_type == "DIAG" and isinstance(val, dict):
            self.latest_diagnostics = dict(val)
            self.diag_signal.emit(self.latest_diagnostics)

    def run(self) -> None:
        self.status_signal.emit("loading", "Initializing microphone & wake word...")
        try:
            with ML_IMPORT_LOCK:
                preimport_base_ml()
                from listen_microservice.main import listen_worker
        except ImportError as exc:
            err = f"Error importing listen microservice: {exc}"
            print(f"[Dhatri Listen] {err}")
            self.status_signal.emit("error", err)
            self.error_signal.emit(err)
            return

        restart_times: Deque[float] = deque()
        worker_thread = self._spawn_worker(listen_worker)

        while not self.shutdown_event.is_set():
            try:
                msg = self.state_queue.get(timeout=0.1)
                self._dispatch_message(msg)
                self._drain_queue()
            except queue.Empty:
                pass

            if worker_thread.is_alive() or self.shutdown_event.is_set():
                continue

            self._drain_queue()
            if self._fatal_mic_error:
                print("[Dhatri Listen] Stopping supervisor after unrecoverable mic error.")
                break

            now = time.monotonic()
            while restart_times and (now - restart_times[0]) > self.restart_window_sec:
                restart_times.popleft()

            if len(restart_times) < self.max_restarts:
                restart_times.append(now)
                attempt = len(restart_times)
                msg = (
                    "Listen worker stopped unexpectedly — restarting "
                    f"({attempt}/{self.max_restarts})..."
                )
                print(f"[Dhatri Listen] {msg}", flush=True)
                self.warn_signal.emit(msg)
                self.state_signal.emit("RECOVERING")
                if self.shutdown_event.wait(1.0):
                    break
                worker_thread = self._spawn_worker(listen_worker)
            else:
                err = (
                    "Microphone listener crashed repeatedly and was stopped. "
                    "Toggle Mic OFF/ON to retry."
                )
                print(f"[Dhatri Listen] {err}", flush=True)
                self.error_signal.emit(err)
                self.state_signal.emit("MIC_ERROR")
                break

        worker_thread.join(timeout=2.5)
        if not self._fatal_mic_error:
            self.status_signal.emit("offline", "Microphone listening paused.")

    def stop(self) -> None:
        self.shutdown_event.set()
        self.manual_trigger_event.clear()
        self.follow_up_event.clear()
        self.wait(3500)
