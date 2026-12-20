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
    soft-speech hysteresis, trailing-silence trimming, and rolling noise floor tracking.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        vad_frame_ms: int = 30,
        silence_threshold: float = 1.4,
        wait_for_speech_threshold: float = 2.5,
        max_recording_seconds: float = 30.0,
        min_speech_rms: float = 120.0,
        adaptive_noise_floor: bool = True,
        noise_floor_window_chunks: int = 100,
        trailing_silence_keep_sec: float = 0.25,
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
        self.trailing_silence_keep_sec = max(0.0, float(trailing_silence_keep_sec))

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
        self._soft_vad_streak = 0
        self._last_speech_chunk_idx = -1
        self._has_started_speaking = False
        self._grace_frames_remaining = 0
        self._peak_post_trigger_rms = 0.0
        self._active_wait_threshold = self.wait_for_speech_threshold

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
    def soft_min_speech_rms(self) -> float:
        """Hysteresis RMS floor for sustained WebRTC-confirmed softer speech."""
        if self.adaptive_noise_floor and len(self._ambient_window) >= 10:
            return max(self.ambient_noise_floor * 1.8, 90.0)
        return min(self.base_min_speech_rms, 90.0)

    @property
    def recording_duration_sec(self) -> float:
        """Current buffered audio duration in seconds (computed from actual sample count)."""
        total_samples = sum(len(chunk) // 2 for chunk in self._recorded_chunks)
        return total_samples / float(self.sample_rate)

    @property
    def has_started_speaking(self) -> bool:
        """True if speech was detected after the post-wake-word grace window."""
        return self._has_started_speaking

    def start_recording(
        self,
        pre_buffer_chunks: Sequence[bytes],
        *,
        wait_for_speech_override: Optional[float] = None,
        grace_frames: int = 5,
    ) -> None:
        """Initialize recording state seeded with pre-detection rolling chunks."""
        self._recorded_chunks = list(pre_buffer_chunks)
        self._silence_frames = 0
        self._speech_frames = 0
        self._soft_vad_streak = 0
        self._last_speech_chunk_idx = -1
        self._has_started_speaking = False
        self._grace_frames_remaining = max(0, int(grace_frames))
        self._peak_post_trigger_rms = 0.0
        self._active_wait_threshold = (
            max(0.5, float(wait_for_speech_override))
            if wait_for_speech_override is not None
            else self.wait_for_speech_threshold
        )

    def abort(self) -> None:
        """Clear active recording buffers cleanly."""
        self._recorded_chunks.clear()
        self._silence_frames = 0
        self._speech_frames = 0
        self._soft_vad_streak = 0
        self._last_speech_chunk_idx = -1
        self._has_started_speaking = False
        self._grace_frames_remaining = 0
        self._peak_post_trigger_rms = 0.0
        self._active_wait_threshold = self.wait_for_speech_threshold

    def feed_chunk(
        self, raw_chunk: bytes, conditioned_np: np.ndarray
    ) -> Tuple[RecordingStatus, float]:
        """
        Append one 30ms chunk and evaluate end-of-utterance conditions.

        Uses DC-blocked conditioned_np for RMS and WebRTC VAD so DC bias does not
        falsify speech energy, with hysteresis to retain quieter spoken syllables.
        """
        self._recorded_chunks.append(raw_chunk)
        rms = compute_rms(conditioned_np)
        if rms > self._peak_post_trigger_rms:
            self._peak_post_trigger_rms = rms

        try:
            raw_vad_speech = bool(
                self.vad.is_speech(conditioned_np.tobytes(), self.sample_rate)
            )
            hard_hit = raw_vad_speech and (rms >= self.effective_min_speech_rms)
            soft_floor = self.soft_min_speech_rms
            if raw_vad_speech and rms >= soft_floor:
                self._soft_vad_streak += 1
            else:
                self._soft_vad_streak = 0

            # Allow sustained (3+ frames = 90ms) or continuing soft speech confirmed by VAD.
            soft_hit = raw_vad_speech and (
                self._soft_vad_streak >= 3
                or (self._has_started_speaking and rms >= soft_floor)
            )
            is_speech = hard_hit or soft_hit

            if self._grace_frames_remaining > 0:
                self._grace_frames_remaining -= 1
            elif not is_speech:
                self._silence_frames += 1
            else:
                self._has_started_speaking = True
                self._speech_frames += 1
                self._silence_frames = 0
                self._last_speech_chunk_idx = len(self._recorded_chunks) - 1
        except Exception:
            self._soft_vad_streak = 0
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
            else self._active_wait_threshold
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
        Validate recorded audio, trim excess trailing silence, and return
        ``(chunks, discard_reason, duration_sec)``.
        """
        chunks = list(self._recorded_chunks)
        has_started = self._has_started_speaking
        last_speech_idx = self._last_speech_chunk_idx
        peak_rms = self._peak_post_trigger_rms
        noise_gate = max(self.ambient_noise_floor * 1.5, 50.0)
        self.abort()

        if has_started and last_speech_idx >= 0 and self.trailing_silence_keep_sec >= 0.0:
            keep_frames = int((self.trailing_silence_keep_sec * 1000.0) / self.vad_frame_ms)
            trim_end = last_speech_idx + 1 + max(0, keep_frames)
            if trim_end < len(chunks):
                chunks = chunks[:trim_end]

        total_samples = sum(len(chunk) // 2 for chunk in chunks)
        duration_sec = total_samples / float(self.sample_rate)

        if duration_sec < 0.3:
            return [], "Recording discarded — audio shorter than 0.3s.", duration_sec

        if not has_started and peak_rms < noise_gate:
            return (
                [],
                "Recording discarded — audio was below noise floor.",
                duration_sec,
            )

        return chunks, None, duration_sec
