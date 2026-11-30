"""Core listen microservice orchestrator: wake word -> VAD -> Whisper STT."""

from __future__ import annotations

import logging
import os
import sys
import time
import warnings
from collections import deque
from typing import Any, Deque, Dict, Optional

import numpy as np

warnings.filterwarnings("ignore")
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.ERROR)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from listen_microservice.diagnostics import ListenDiagnostics  # noqa: E402
from listen_microservice.speech_recorder import RecordingStatus, SpeechRecorder  # noqa: E402
from listen_microservice.stream_manager import StreamManager  # noqa: E402
from listen_microservice.transcriber import (  # noqa: E402
    Transcriber,
    clean_transcribed_prompt,
)
from listen_microservice.wake_word_detector import (  # noqa: E402
    AudioConditioner,
    WakeWordDetector,
    compute_rms,
)

# --- Default Configuration Constants ---
WAKE_WORD_MODEL = os.path.join(BASE_DIR, "models", "dhatri.onnx")
WHISPER_MODELS_DIR = os.path.join(BASE_DIR, "models")
WHISPER_MODEL_SIZE = "base.en"

SAMPLE_RATE = 16000
CHUNK_SIZE = 1280  # 80ms chunk at 16kHz
VAD_FRAME_MS = 30  # WebRTC VAD requires 10, 20, or 30ms frames
VAD_CHUNK_SIZE = int(SAMPLE_RATE * VAD_FRAME_MS / 1000)

SILENCE_DURATION_THRESHOLD = 1.4
WAIT_FOR_SPEECH_THRESHOLD = 2.5
MAX_RECORDING_SECONDS = 30.0
MIN_SPEECH_RMS = 180.0

WAKE_WORD_THRESHOLD = 0.3
PRE_DETECTION_BUFFER_CHUNKS = 5  # ~400ms rolling pre-buffer at 80ms/chunk

__all__ = [
    "clean_transcribed_prompt",
    "listen_worker",
    "SAMPLE_RATE",
    "CHUNK_SIZE",
    "VAD_FRAME_MS",
    "VAD_CHUNK_SIZE",
    "SILENCE_DURATION_THRESHOLD",
    "WAIT_FOR_SPEECH_THRESHOLD",
    "MAX_RECORDING_SECONDS",
    "MIN_SPEECH_RMS",
    "WAKE_WORD_THRESHOLD",
]


def _emit(
    state_queue: Any, msg_type: str, value: Any, **extra: Any
) -> None:
    """Push a message onto state_queue with backpressure dropping for high-rate metrics."""
    if state_queue is None:
        return
    if msg_type in ("RMS", "DIAG"):
        try:
            if state_queue.qsize() > 50:
                return
        except Exception:
            pass
    payload: Dict[str, Any] = {"type": msg_type, "value": value}
    if extra:
        payload.update(extra)
    try:
        state_queue.put(payload)
    except Exception:
        pass


def _await_transcription(
    future: Any,
    stream_manager: StreamManager,
    shutdown_event: Any,
    timeout_sec: float,
) -> tuple[str, bool, bool]:
    """Wait for transcription future while draining mic stream to avoid overflow."""
    deadline = time.monotonic() + timeout_sec
    while not future.done():
        if shutdown_event and shutdown_event.is_set():
            return "", False, False
        if time.monotonic() >= deadline:
            return "", True, True
        stream_manager.drain()
        time.sleep(0.05)
    text, was_err = future.result()
    return text, was_err, False


def _handle_post_mute_resync(
    stream_manager: StreamManager,
    conditioner: AudioConditioner,
    detector: WakeWordDetector,
    pre_buffer: Deque[bytes],
) -> None:
    """Reset buffers cleanly when echo-mute ends so stale audio does not false-trigger."""
    stream_manager.drain()
    conditioner.reset()
    detector.flush()
    pre_buffer.clear()


class _ListenPipeline:
    """Internal stateful coordinator backing listen_worker()."""

    def __init__(
        self,
        shutdown_event: Any,
        state_queue: Any,
        mute_event: Any,
        input_device_index: Optional[int],
        wake_word_threshold: Optional[float],
        silence_threshold: Optional[float],
        min_speech_rms: Optional[float],
        options: Dict[str, Any],
    ) -> None:
        self.shutdown_event = shutdown_event
        self.state_queue = state_queue
        self.mute_event = mute_event
        self.options = options

        active_ww_thresh = (
            float(wake_word_threshold)
            if wake_word_threshold is not None
            else WAKE_WORD_THRESHOLD
        )
        active_silence = (
            float(silence_threshold)
            if silence_threshold is not None
            else SILENCE_DURATION_THRESHOLD
        )
        active_min_rms = (
            float(min_speech_rms) if min_speech_rms is not None else MIN_SPEECH_RMS
        )

        self.barge_in_enabled = bool(options.get("barge_in_enabled", False))
        self.transcription_timeout_sec = float(
            options.get("transcription_timeout_sec", 10.0)
        )

        self.diagnostics = ListenDiagnostics(
            effective_wake_threshold=active_ww_thresh,
        )

        def on_event(msg_type: str, value: str) -> None:
            _emit(self.state_queue, msg_type, value)

        self.conditioner = AudioConditioner(
            sample_rate=SAMPLE_RATE,
            enabled=bool(options.get("enable_dc_blocker", True)),
        )
        self.detector = WakeWordDetector(
            model_spec=options.get("wake_word_model") or WAKE_WORD_MODEL,
            models_dir=WHISPER_MODELS_DIR,
            threshold=active_ww_thresh,
            vad_threshold=float(options.get("wake_word_vad_threshold", 0.0)),
            patience_frames=int(options.get("wake_word_patience", 2)),
            cooldown_sec=float(options.get("wake_word_cooldown_sec", 1.5)),
            phantom_auto_raise=bool(options.get("phantom_trigger_auto_raise", True)),
            verifier_path=options.get("wake_word_verifier_path"),
        )
        self.diagnostics.wake_word_model = self.detector.active_model_name
        if self.detector.init_warning:
            _emit(self.state_queue, "WARN", self.detector.init_warning)

        self.recorder = SpeechRecorder(
            sample_rate=SAMPLE_RATE,
            vad_frame_ms=VAD_FRAME_MS,
            silence_threshold=active_silence,
            wait_for_speech_threshold=WAIT_FOR_SPEECH_THRESHOLD,
            max_recording_seconds=MAX_RECORDING_SECONDS,
            min_speech_rms=active_min_rms,
            adaptive_noise_floor=bool(options.get("adaptive_noise_floor", True)),
            noise_floor_window_chunks=int(
                options.get("noise_floor_window_chunks", 100)
            ),
        )

        self.transcriber = Transcriber(
            model_size=WHISPER_MODEL_SIZE,
            models_dir=WHISPER_MODELS_DIR,
            sample_rate=SAMPLE_RATE,
            timeout_sec=self.transcription_timeout_sec,
            wake_word_aliases=self.detector.get_wake_word_aliases(),
            initial_prompt=f"{self.detector.active_model_name.replace('_', ' ').title()}.",
            event_callback=on_event,
        )
        self.transcriber.load_model_async()

        self.stream_manager = StreamManager(
            sample_rate=SAMPLE_RATE,
            chunk_size=CHUNK_SIZE,
            requested_index=input_device_index,
            requested_name=options.get("input_device_name"),
            requested_host_api=options.get("input_device_host_api"),
            max_reconnect_attempts=int(
                options.get("max_stream_reconnect_attempts", 10)
            ),
            shutdown_event=shutdown_event,
            event_callback=on_event,
        )

        self.pre_buffer: Deque[bytes] = deque(maxlen=PRE_DETECTION_BUFFER_CHUNKS)
        self.state = "WAKEWORD"
        self._was_muted = False
        self._last_diag_emit = time.monotonic()

    def _emit_state(self, new_state: str) -> None:
        self.state = new_state
        _emit(self.state_queue, "STATE", new_state)

    def _maybe_emit_diagnostics(self) -> None:
        now = time.monotonic()
        if (now - self._last_diag_emit) < 5.0:
            return
        self._last_diag_emit = now
        self.diagnostics.active_device_name = self.stream_manager.active_name
        self.diagnostics.stream_reconnections = self.stream_manager.reconnect_count
        self.diagnostics.ambient_noise_floor_rms = self.recorder.ambient_noise_floor
        self.diagnostics.effective_wake_threshold = self.detector.effective_threshold
        self.diagnostics.whisper_status = self.transcriber.status.value
        _emit(self.state_queue, "DIAG", self.diagnostics.to_dict())

    def _step_wakeword(self) -> bool:
        """Process one 80ms frame in WAKEWORD state. Returns False if stream died."""
        is_muted = bool(self.mute_event and self.mute_event.is_set())
        if is_muted and not self.barge_in_enabled:
            self.stream_manager.drain()
            self.pre_buffer.clear()
            self._was_muted = True
            time.sleep(0.04)
            return True

        if self._was_muted:
            _handle_post_mute_resync(
                self.stream_manager,
                self.conditioner,
                self.detector,
                self.pre_buffer,
            )
            self._was_muted = False

        chunk = self.stream_manager.read_chunk(CHUNK_SIZE)
        if chunk is None:
            return False

        audio_np = np.frombuffer(chunk, dtype=np.int16)
        conditioned = self.conditioner.process(audio_np)
        self.recorder.update_noise_floor(compute_rms(conditioned))
        self.pre_buffer.append(chunk)

        barge_in_thresh = (
            max(self.detector.effective_threshold + 0.2, 0.55)
            if is_muted
            else None
        )
        hit = self.detector.feed_chunk(
            conditioned, debug_log=True, threshold_override=barge_in_thresh
        )
        if hit is not None:
            mdl, score = hit
            self.diagnostics.wake_word_triggers += 1
            print(f"\n*** Wake Word Detected! ({mdl}: {score:.2f}) ***")
            print("Listening to your command...", flush=True)
            self._emit_state("RECORDING")
            self.recorder.start_recording(list(self.pre_buffer))
            self.pre_buffer.clear()
        else:
            self._maybe_emit_diagnostics()
        return True

    def _step_recording(self) -> bool:
        """Process one 30ms frame in RECORDING state. Returns False if stream died."""
        if self.mute_event and self.mute_event.is_set() and not self.barge_in_enabled:
            self.recorder.abort()
            _handle_post_mute_resync(
                self.stream_manager,
                self.conditioner,
                self.detector,
                self.pre_buffer,
            )
            self._was_muted = True
            self._emit_state("WAKEWORD")
            return True

        chunk = self.stream_manager.read_chunk(VAD_CHUNK_SIZE)
        if chunk is None:
            return False

        audio_np = np.frombuffer(chunk, dtype=np.int16)
        conditioned = self.conditioner.process(audio_np)
        status, rms = self.recorder.feed_chunk(chunk, conditioned)
        _emit(self.state_queue, "RMS", rms)

        if status != RecordingStatus.RECORDING:
            self._finish_recording()
        return True

    def _finish_recording(self) -> None:
        chunks, discard_reason, duration_sec = self.recorder.finalize()
        if discard_reason:
            print(f"[Dhatri Listen] {discard_reason}", flush=True)
            if "below noise floor" in discard_reason:
                self.diagnostics.false_triggers += 1
                _emit(self.state_queue, "WARN", discard_reason)
                warn_boost = self.detector.record_outcome(was_empty=True)
                if warn_boost:
                    _emit(self.state_queue, "WARN", warn_boost)
            self._reset_to_wakeword()
            return

        print(f"Processing command (recorded {duration_sec:.1f}s)...", flush=True)
        self._emit_state("PROCESSING")
        started = time.monotonic()
        future = self.transcriber.start_transcription(chunks)
        text, was_err, timed_out = _await_transcription(
            future,
            self.stream_manager,
            self.shutdown_event,
            self.transcription_timeout_sec,
        )
        latency_ms = (time.monotonic() - started) * 1000.0

        if timed_out:
            warn_msg = (
                f"Transcription timed out after {self.transcription_timeout_sec:.0f}s "
                f"(audio was {duration_sec:.1f}s)."
            )
            print(f"[Dhatri Listen] {warn_msg}", flush=True)
            _emit(self.state_queue, "WARN", warn_msg)

        self.diagnostics.record_transcription(
            success=bool(text), latency_ms=latency_ms, timed_out=timed_out
        )
        if text:
            self.detector.record_outcome(was_empty=False)
            _emit(self.state_queue, "TEXT", text)
        else:
            self.diagnostics.false_triggers += 1
            warn_boost = self.detector.record_outcome(was_empty=True)
            if warn_boost:
                _emit(self.state_queue, "WARN", warn_boost)
            if duration_sec > 1.5 and not was_err:
                _emit(
                    self.state_queue,
                    "MISSED",
                    "empty_transcription",
                    recording_duration=round(duration_sec, 1),
                )

        self._reset_to_wakeword()

    def _reset_to_wakeword(self) -> None:
        self.detector.start_cooldown()
        self.detector.flush()
        self.stream_manager.drain()
        self.conditioner.reset()
        self.pre_buffer.clear()
        self._emit_state("WAKEWORD")

    def run(self) -> None:
        """Open audio stream and execute the listen loop until shutdown or fatal mic loss."""
        if not self.stream_manager.open_stream():
            if not self.stream_manager.reconnect():
                return

        self.diagnostics.active_device_name = self.stream_manager.active_name
        print("\n=======================================================")
        print(f" Listening for wake word: '{self.detector.active_model_display}'")
        print("=======================================================\n", flush=True)
        self._emit_state("WAKEWORD")

        try:
            while not (self.shutdown_event and self.shutdown_event.is_set()):
                if self.state == "WAKEWORD":
                    if not self._step_wakeword():
                        break
                elif self.state == "RECORDING":
                    if not self._step_recording():
                        break
        except KeyboardInterrupt:
            print("\nStopping...")
        finally:
            self.transcriber.shutdown()
            self.stream_manager.close()


def listen_worker(
    shutdown_event=None,
    state_queue=None,
    mute_event=None,
    input_device_index=None,
    wake_word_threshold=None,
    silence_threshold=None,
    min_speech_rms=None,
    **options: Any,
) -> None:
    """Entry point for running the listen microservice in a worker thread or standalone."""
    print("Initializing listen microservice...", flush=True)
    pipeline = _ListenPipeline(
        shutdown_event=shutdown_event,
        state_queue=state_queue,
        mute_event=mute_event,
        input_device_index=input_device_index,
        wake_word_threshold=wake_word_threshold,
        silence_threshold=silence_threshold,
        min_speech_rms=min_speech_rms,
        options=options,
    )
    pipeline.run()


if __name__ == "__main__":
    listen_worker()
