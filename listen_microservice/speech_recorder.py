"""Adaptive Voice Activity Detection (VAD) and speech recording buffer."""

from __future__ import annotations

from collections import deque
from enum import Enum
from typing import Any, Deque, List, Optional, Sequence, Tuple

import numpy as np
import webrtcvad

from listen_microservice.wake_word_detector import compute_rms


class RecordingStatus(str, Enum):
    """Frame-level outcome returned by SpeechRecorder.feed_chunk."""

    RECORDING = "RECORDING"
    SILENCE_TIMEOUT = "SILENCE_TIMEOUT"
    MAX_DURATION = "MAX_DURATION"


class SpeechRecorder:
    """
    Captures post-wake-word audio with DC-conditioned WebRTC VAD,
    rolling ambient noise floor estimation, and adaptive silence timing.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        vad_frame_ms: int = 30,
        silence_threshold: float = 1.4,
        wait_for_speech_threshold: float = 2.5,
        max_recording_seconds: float = 30.0,
        min_speech_rms: float = 180.0,
        adaptive_noise_floor: bool = True,
        noise_floor_window_chunks: int = 100,
        vad_mode: int = 2,
        vad_instance: Optional[Any] = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.vad_frame_ms = vad_frame_ms
        self.vad_chunk_size = int(sample_rate * vad_frame_ms / 1000)
        self.silence_threshold = float(silence_threshold)
        self.wait_for_speech_threshold = float(wait_for_speech_threshold)
        self.max_recording_seconds = float(max_recording_seconds)
        self.base_min_speech_rms = float(min_speech_rms)
        self.adaptive_noise_floor = bool(adaptive_noise_floor)

        if vad_instance is not None:
            self.vad = vad_instance
        else:
            self.vad = webrtcvad.Vad()
            self.vad.set_mode(vad_mode)

        self._ambient_window: Deque[float] = deque(
            maxlen=max(10, int(noise_floor_window_chunks))
        )
        self._recorded_chunks: List[bytes] = []
        self._silence_frames = 0
        self._speech_frames = 0
        self._has_started_speaking = False
        self._grace_frames_remaining = 0
        self._peak_post_trigger_rms = 0.0

    def update_noise_floor(self, conditioned_rms: float) -> None:
        """Record one WAKEWORD-state conditioned RMS sample for ambient noise tracking."""
        self._ambient_window.append(max(0.0, float(conditioned_rms)))

    @property
    def ambient_noise_floor(self) -> float:
        """Median conditioned RMS of recent ambient audio."""
        if not self._ambient_window:
            return 0.0
        return float(np.median(np.array(self._ambient_window, dtype=np.float32)))

    @property
    def effective_min_speech_rms(self) -> float:
        """Dynamic minimum RMS gate combining configured floor and ambient noise."""
        if self.adaptive_noise_floor and len(self._ambient_window) >= 10:
            return max(self.base_min_speech_rms, self.ambient_noise_floor * 2.5)
        return self.base_min_speech_rms

    @property
    def recording_duration_sec(self) -> float:
        """Current buffered audio duration in seconds (computed from actual sample count)."""
        total_samples = sum(len(chunk) // 2 for chunk in self._recorded_chunks)
        return total_samples / float(self.sample_rate)

    @property
    def has_started_speaking(self) -> bool:
        """True if speech was detected after the post-wake-word grace window."""
        return self._has_started_speaking

    def start_recording(self, pre_buffer_chunks: Sequence[bytes]) -> None:
        """Initialize recording state seeded with pre-detection rolling chunks."""
        self._recorded_chunks = list(pre_buffer_chunks)
        self._silence_frames = 0
        self._speech_frames = 0
        self._has_started_speaking = False
        self._grace_frames_remaining = 5  # ~150ms grace for wake word tail
        self._peak_post_trigger_rms = 0.0

    def abort(self) -> None:
        """Clear active recording buffers cleanly."""
        self._recorded_chunks.clear()
        self._silence_frames = 0
        self._speech_frames = 0
        self._has_started_speaking = False
        self._grace_frames_remaining = 0
        self._peak_post_trigger_rms = 0.0

    def feed_chunk(
        self, raw_chunk: bytes, conditioned_np: np.ndarray
    ) -> Tuple[RecordingStatus, float]:
        """
        Append one 30ms chunk and evaluate end-of-utterance conditions.

        Uses DC-blocked conditioned_np for RMS and WebRTC VAD so DC bias does not
        falsify speech energy.
        """
        self._recorded_chunks.append(raw_chunk)
        rms = compute_rms(conditioned_np)
        if rms > self._peak_post_trigger_rms:
            self._peak_post_trigger_rms = rms

        try:
            raw_vad_speech = bool(
                self.vad.is_speech(conditioned_np.tobytes(), self.sample_rate)
            )
            is_speech = raw_vad_speech and (rms >= self.effective_min_speech_rms)
            if self._grace_frames_remaining > 0:
                self._grace_frames_remaining -= 1
            elif not is_speech:
                self._silence_frames += 1
            else:
                self._has_started_speaking = True
                self._speech_frames += 1
                self._silence_frames = 0
        except Exception:
            self._silence_frames += 1

        speech_sec = (self._speech_frames * self.vad_frame_ms) / 1000.0
        active_silence_sec = (
            max(self.silence_threshold, 1.8)
            if speech_sec > 5.0
            else self.silence_threshold
        )
        threshold_sec = (
            active_silence_sec
            if self._has_started_speaking
            else self.wait_for_speech_threshold
        )
        current_threshold_frames = int((threshold_sec * 1000.0) / self.vad_frame_ms)

        duration_sec = self.recording_duration_sec
        if duration_sec >= self.max_recording_seconds:
            return RecordingStatus.MAX_DURATION, rms
        if self._silence_frames > current_threshold_frames:
            return RecordingStatus.SILENCE_TIMEOUT, rms
        return RecordingStatus.RECORDING, rms

    def finalize(self) -> Tuple[List[bytes], Optional[str], float]:
        """
        Validate recorded audio quality and return (chunks, discard_reason, duration_sec).

        Returns empty chunks and a reason string if the recording should be discarded
        without invoking Whisper.
        """
        chunks = list(self._recorded_chunks)
        duration_sec = self.recording_duration_sec
        has_started = self._has_started_speaking
        peak_rms = self._peak_post_trigger_rms
        noise_gate = max(self.ambient_noise_floor * 1.5, 50.0)
        self.abort()

        if duration_sec < 0.3:
            return [], "Recording discarded — audio shorter than 0.3s.", duration_sec

        if not has_started and peak_rms < noise_gate:
            return (
                [],
                "Recording discarded — audio was below noise floor.",
                duration_sec,
            )

        return chunks, None, duration_sec
