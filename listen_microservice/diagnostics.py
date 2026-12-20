"""Diagnostic counters and telemetry snapshots for the listen microservice."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict


@dataclass
class ListenDiagnostics:
    """Tracks runtime health, wake-word, and transcription metrics."""

    active_device_name: str = ""
    wake_word_model: str = "dhatri.onnx"
    wake_word_triggers: int = 0
    false_triggers: int = 0
    vad_rejected_triggers: int = 0
    successful_transcriptions: int = 0
    failed_transcriptions: int = 0
    transcription_timeouts: int = 0
    stream_reconnections: int = 0
    avg_transcription_latency_ms: float = 0.0
    ambient_noise_floor_rms: float = 0.0
    effective_wake_threshold: float = 0.3
    whisper_status: str = "NOT_LOADED"
    stt_model: str = "base.en"
    stt_device: str = "cpu"
    stt_languages: str = "en,te"
    last_detected_language: str = "en"
    uptime_seconds: float = 0.0
    _started_at: float = field(default_factory=time.monotonic, repr=False)
    _latency_samples: int = field(default=0, repr=False)

    def record_transcription(
        self,
        success: bool,
        latency_ms: float,
        timed_out: bool = False,
    ) -> None:
        """Update transcription outcome counters and running average latency."""
        if timed_out:
            self.transcription_timeouts += 1
        if success:
            self.successful_transcriptions += 1
        else:
            self.failed_transcriptions += 1

        if latency_ms >= 0.0:
            self._latency_samples += 1
            n = self._latency_samples
            self.avg_transcription_latency_ms = (
                self.avg_transcription_latency_ms * ((n - 1) / n) + latency_ms / n
            )

    def to_dict(self) -> Dict[str, Any]:
        """Return a serializable snapshot of public diagnostic counters."""
        self.uptime_seconds = round(time.monotonic() - self._started_at, 1)
        data = asdict(self)
        data.pop("_started_at", None)
        data.pop("_latency_samples", None)
        data["avg_transcription_latency_ms"] = round(
            self.avg_transcription_latency_ms, 1
        )
        data["ambient_noise_floor_rms"] = round(self.ambient_noise_floor_rms, 1)
        data["effective_wake_threshold"] = round(self.effective_wake_threshold, 3)
        return data
