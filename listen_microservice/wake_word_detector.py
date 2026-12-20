"""Audio DC-conditioning and hardened OpenWakeWord wake-word detector."""

from __future__ import annotations

import os
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, Optional, Tuple

import numpy as np
from openwakeword.model import Model
from scipy.signal import butter, sosfilt, sosfilt_zi

BUILTIN_WAKE_WORD_ALIASES: Dict[str, Tuple[str, ...]] = {
    "dhatri": (
        "dhatri",
        "dhathri",
        "dhadri",
        "dadri",
        "daudry",
        "dathri",
        "dhatree",
        "dhathree",
        "dotri",
        "ధాత్రి",
        "దాత్రి",
        "ధత్రి",
        "దత్రి",
        "దాద్రి",
        "ధాద్రి",
        "धात्री",
        "दात्री",
        "धत्री",
        "दाद्री",
    ),
    "alexa": ("alexa",),
    "hey_jarvis": ("hey jarvis", "jarvis"),
    "hey_mycroft": ("hey mycroft", "mycroft"),
    "hey_rhasspy": ("hey rhasspy", "rhasspy"),
    "timer": ("timer",),
    "weather": ("weather",),
}


def compute_rms(audio_np: np.ndarray) -> float:
    """Compute float32 RMS level of a 16-bit PCM array safely without overflow."""
    if audio_np.size == 0:
        return 0.0
    arr = audio_np.astype(np.float32)
    return float(np.sqrt(np.mean(np.square(arr))))


def condition_full_clip(
    audio_np: np.ndarray,
    sample_rate: int = 16000,
    cutoff_hz: float = 80.0,
) -> np.ndarray:
    """Apply zero-transient 80Hz high-pass DC removal to a complete 1D PCM clip."""
    if audio_np.size == 0:
        return audio_np
    sos = butter(2, cutoff_hz, btype="highpass", fs=sample_rate, output="sos")
    arr = audio_np.astype(np.float32)
    zi = sosfilt_zi(sos) * float(arr[0])
    filtered, _ = sosfilt(sos, arr, zi=zi)
    return np.clip(filtered, -32768.0, 32767.0).astype(np.int16)


class AudioConditioner:
    """Stateful streaming 80Hz Butterworth high-pass filter to strip DC offset & hum."""

    def __init__(
        self,
        sample_rate: int = 16000,
        cutoff_hz: float = 80.0,
        enabled: bool = True,
    ) -> None:
        self.sample_rate = sample_rate
        self.cutoff_hz = cutoff_hz
        self.enabled = enabled
        self._sos = butter(
            2, cutoff_hz, btype="highpass", fs=sample_rate, output="sos"
        )
        self._base_zi = sosfilt_zi(self._sos)
        self._zi: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Reset filter state so the next chunk starts without DC step ringing."""
        self._zi = None

    def process(self, audio_np: np.ndarray) -> np.ndarray:
        """Filter one int16 PCM chunk while preserving state across chunk boundaries."""
        if not self.enabled or audio_np.size == 0:
            return audio_np.astype(np.int16, copy=False)

        arr = audio_np.astype(np.float32)
        if self._zi is None:
            self._zi = self._base_zi * float(arr[0])

        filtered, self._zi = sosfilt(self._sos, arr, zi=self._zi)
        return np.clip(filtered, -32768.0, 32767.0).astype(np.int16)


class WakeWordDetector:
    """
    OpenWakeWord wrapper with Silero VAD gating, multi-frame patience,
    fast silence flushing, temporal cooldown, and phantom-trigger suppression.
    """

    def __init__(
        self,
        model_spec: Optional[str] = None,
        models_dir: Optional[str] = None,
        threshold: float = 0.3,
        vad_threshold: float = 0.0,
        patience_frames: int = 2,
        cooldown_sec: float = 1.5,
        phantom_auto_raise: bool = True,
        verifier_path: Optional[str] = None,
        verifier_threshold: float = 0.2,
        model_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.base_threshold = float(threshold)
        self.vad_threshold = float(vad_threshold)
        self.patience_frames = max(1, int(patience_frames))
        self.cooldown_sec = max(0.0, float(cooldown_sec))
        self.phantom_auto_raise = bool(phantom_auto_raise)

        self._threshold_boost = 0.0
        self._last_phantom_time = 0.0
        self._empty_trigger_times: Deque[float] = deque(maxlen=10)
        self._cooldown_until = 0.0
        self._needs_rearm = False
        self._below_rearm_frames = 0
        self._consecutive_hits: Dict[str, int] = {}

        self.active_model_name = "dhatri"
        self.active_model_display = "DHATRI"
        self.init_warning: Optional[str] = None
        self.using_fallback = False

        resolved_target = self._resolve_model_target(model_spec, models_dir)
        self.oww = self._init_oww_model(
            resolved_target,
            verifier_path,
            verifier_threshold,
            model_factory,
        )
        # Ensure clean baseline buffer rather than OWW's 4s random-noise init buffer
        self.flush()

    def _resolve_model_target(
        self, model_spec: Optional[str], models_dir: Optional[str]
    ) -> str:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        models_dir = models_dir or os.path.join(base_dir, "models")
        spec = (model_spec or "dhatri.onnx").strip()

        # Check built-in OWW pretrained model name (e.g. "hey_jarvis", "alexa")
        norm_spec = spec.lower().replace(" ", "_")
        if (
            not spec.endswith((".onnx", ".tflite"))
            and os.path.sep not in spec
            and "/" not in spec
        ):
            candidate_file = os.path.join(models_dir, f"{spec}.onnx")
            if os.path.exists(candidate_file):
                self.active_model_name = os.path.splitext(os.path.basename(candidate_file))[0]
                self.active_model_display = self.active_model_name.replace("_", " ").upper()
                return candidate_file
            if norm_spec in BUILTIN_WAKE_WORD_ALIASES:
                self.active_model_name = norm_spec
                self.active_model_display = norm_spec.replace("_", " ").upper()
                return norm_spec

        # Treat as path relative to models_dir if not absolute
        candidate_path = spec if os.path.isabs(spec) else os.path.join(models_dir, spec)
        if os.path.exists(candidate_path):
            self.active_model_name = os.path.splitext(os.path.basename(candidate_path))[0]
            self.active_model_display = self.active_model_name.replace("_", " ").upper()
            return candidate_path

        self.using_fallback = True
        self.active_model_name = "alexa"
        self.active_model_display = "ALEXA (Fallback)"
        self.init_warning = (
            f"Custom wake word model not found at {candidate_path}; "
            "falling back to built-in 'alexa'."
        )
        print(f"[Dhatri Listen] WARNING: {self.init_warning}", flush=True)
        return "alexa"

    def _init_oww_model(
        self,
        target: str,
        verifier_path: Optional[str],
        verifier_threshold: float,
        model_factory: Optional[Callable[..., Any]],
    ) -> Any:
        factory = model_factory or Model
        kwargs: Dict[str, Any] = {
            "wakeword_models": [target],
            "inference_framework": "onnx",
        }
        if self.vad_threshold > 0.0:
            kwargs["vad_threshold"] = self.vad_threshold
        if verifier_path and os.path.exists(verifier_path):
            kwargs["custom_verifier_models"] = {self.active_model_name: verifier_path}
            kwargs["custom_verifier_threshold"] = float(verifier_threshold)

        try:
            return factory(**kwargs)
        except Exception as exc:
            if "vad_threshold" in kwargs:
                print(
                    f"[Dhatri Listen] Silero VAD unavailable ({exc}); "
                    "continuing without OWW VAD gate.",
                    flush=True,
                )
                kwargs.pop("vad_threshold", None)
                return factory(**kwargs)
            raise

    @property
    def effective_threshold(self) -> float:
        """Current detection threshold including any temporary phantom-trigger boost."""
        return min(0.60, max(0.05, self.base_threshold + self._threshold_boost))

    def get_wake_word_aliases(self) -> Tuple[str, ...]:
        """Return Whisper transcription aliases matching the active wake word."""
        key = self.active_model_name.lower()
        for prefix, aliases in BUILTIN_WAKE_WORD_ALIASES.items():
            if key == prefix or key.startswith(prefix):
                return aliases
        return (key.replace("_", " "),)

    def _decay_threshold_boost(self, now: float) -> None:
        if self._threshold_boost > 0.0 and (now - self._last_phantom_time) >= 120.0:
            self._threshold_boost = max(0.0, self._threshold_boost - 0.05)
            self._last_phantom_time = now

    def feed_chunk(
        self,
        conditioned_pcm: np.ndarray,
        debug_log: bool = False,
        threshold_override: Optional[float] = None,
    ) -> Optional[Tuple[str, float]]:
        """
        Evaluate one 1280-sample conditioned int16 chunk.

        Returns (model_name, score) when patience and guards are satisfied, else None.
        """
        now = time.monotonic()
        self._decay_threshold_boost(now)

        prediction = self.oww.predict(conditioned_pcm)
        if not prediction:
            return None

        max_score = max(float(v) for v in prediction.values())
        if self._needs_rearm:
            if max_score < 0.10:
                self._below_rearm_frames += 1
                if self._below_rearm_frames >= 3:
                    self._needs_rearm = False
                    self._below_rearm_frames = 0
            else:
                self._below_rearm_frames = 0
            return None

        if now < self._cooldown_until:
            return None

        threshold = (
            float(threshold_override)
            if threshold_override is not None
            else self.effective_threshold
        )
        for mdl, raw_score in prediction.items():
            score = float(raw_score)
            if debug_log and 0.08 < score <= threshold:
                print(
                    f"[WakeWord Debug] Hear speech! '{mdl}' confidence: "
                    f"{score:.2f} (Needs >= {threshold:.2f})",
                    flush=True,
                )

            if score >= threshold:
                hits = self._consecutive_hits.get(mdl, 0) + 1
                self._consecutive_hits[mdl] = hits
                if hits >= self.patience_frames:
                    self._consecutive_hits.clear()
                    self._needs_rearm = True
                    self._below_rearm_frames = 0
                    return mdl, score
            else:
                self._consecutive_hits[mdl] = 0

        return None

    def start_cooldown(self) -> None:
        """Start post-utterance cooldown lockout before next wake-word trigger."""
        self._cooldown_until = time.monotonic() + self.cooldown_sec

    def flush(self) -> None:
        """
        Flush OpenWakeWord prediction and feature buffers using clean zeros.

        Avoids owwModel.reset(), which computes 4s of random-noise embeddings on CPU
        and introduces a 5-frame (400ms) prediction blind spot.
        """
        self._consecutive_hits.clear()
        self._needs_rearm = False
        self._below_rearm_frames = 0
        if hasattr(self.oww, "prediction_buffer"):
            self.oww.prediction_buffer.clear()
        if hasattr(self.oww, "vad") and hasattr(self.oww.vad, "reset_states"):
            try:
                self.oww.vad.reset_states()
            except Exception:
                pass

        silence = np.zeros(1280, dtype=np.int16)
        for _ in range(16):
            self.oww.predict(silence)

    def record_outcome(self, was_empty: bool) -> Optional[str]:
        """
        Track whether a wake-word trigger led to a valid utterance.

        Returns an optional warning message if phantom triggers cause threshold boost.
        """
        now = time.monotonic()
        if not was_empty:
            self._empty_trigger_times.clear()
            if self._threshold_boost > 0.0:
                self._threshold_boost = max(0.0, self._threshold_boost - 0.05)
            return None

        self._empty_trigger_times.append(now)
        while self._empty_trigger_times and (now - self._empty_trigger_times[0]) > 30.0:
            self._empty_trigger_times.popleft()

        if self.phantom_auto_raise and len(self._empty_trigger_times) >= 3:
            self._empty_trigger_times.clear()
            self._last_phantom_time = now
            old = self.effective_threshold
            self._threshold_boost = min(0.30, self._threshold_boost + 0.05)
            new_t = self.effective_threshold
            if new_t > old:
                msg = (
                    "Phantom wake-word triggers detected — temporarily raising "
                    f"wake word threshold from {old:.2f} to {new_t:.2f}."
                )
                print(f"[Dhatri Listen] {msg}", flush=True)
                return msg
        return None
