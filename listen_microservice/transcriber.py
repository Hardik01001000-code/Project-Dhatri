"""Thread-safe Faster-Whisper wrapper with timeout, lazy retry, and hallucination checks."""

from __future__ import annotations

import os
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from enum import Enum
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np
from faster_whisper import WhisperModel

from listen_microservice.wake_word_detector import condition_full_clip

HALLUCINATIONS = {
    "you",
    "thanks for watching",
    "thank you",
    "thank you for watching",
    "thank you for listening",
    "please subscribe",
    "subscribe to my channel",
    "see you next time",
    "bye",
}

_DEFAULT_WAKE_WORDS = (
    "dhatri",
    "dhathri",
    "dhadri",
    "dadri",
    "daudry",
    "dathri",
    "alexa",
)

_REPETITION_RE = re.compile(r"\b(\w+)(?:\s+\1\b){2,}", re.IGNORECASE)


class ModelStatus(str, Enum):
    """Lifecycle states of the Faster-Whisper model."""

    NOT_LOADED = "NOT_LOADED"
    LOADING = "LOADING"
    LOADED = "LOADED"
    FAILED = "FAILED"
    PERMANENTLY_FAILED = "PERMANENTLY_FAILED"


def clean_transcribed_prompt(
    text: str, extra_wake_words: Optional[Sequence[str]] = None
) -> str:
    """
    Strip leading wake words/variants and punctuation, then capitalize command text.

    Returns an empty string if the utterance contained only the wake word.
    """
    if not text:
        return ""

    cleaned = text.strip()
    variants = list(_DEFAULT_WAKE_WORDS)
    if extra_wake_words:
        for item in extra_wake_words:
            item_clean = item.strip()
            if item_clean and item_clean.lower() not in variants:
                variants.append(item_clean.lower())

    escaped = "|".join(re.escape(v) for v in sorted(variants, key=len, reverse=True))
    wake_pattern = re.compile(
        rf"^\s*(?:(?:hey|ok|okay|hi|hello|dear)[,;\s]+)?(?:{escaped})(?:[\s,\.!\?:;-]+|$)",
        re.IGNORECASE,
    )

    match = wake_pattern.match(cleaned)
    if match:
        cleaned = cleaned[match.end() :].strip()

    cleaned = re.sub(r"^[,\.!\?:;\s\-_]+", "", cleaned).strip()
    if cleaned:
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned


def is_hallucination(text: str, duration_sec: float) -> bool:
    """Detect common Whisper silence artifacts, token loops, and length anomalies."""
    if not text or not text.strip():
        return True

    normalized = text.lower().strip().rstrip(".!?")
    if normalized in HALLUCINATIONS:
        return True

    if _REPETITION_RE.search(normalized):
        return True

    if duration_sec < 5.0 and len(text.split()) > 200:
        return True

    return False


def resolve_whisper_model_path(model_size: str, models_dir: str) -> str:
    """Return local HuggingFace snapshot directory if cached for offline loading."""
    base_hf_dir = os.path.join(
        models_dir, f"models--Systran--faster-whisper-{model_size}", "snapshots"
    )
    if os.path.exists(base_hf_dir):
        snapshots = [
            os.path.join(base_hf_dir, entry)
            for entry in os.listdir(base_hf_dir)
            if os.path.isdir(os.path.join(base_hf_dir, entry))
        ]
        if snapshots:
            return snapshots[0]
    return model_size


class Transcriber:
    """Manages Faster-Whisper loading, resilient inference, and text cleanup."""

    def __init__(
        self,
        model_size: str = "base.en",
        models_dir: Optional[str] = None,
        sample_rate: int = 16000,
        timeout_sec: float = 10.0,
        max_load_failures: int = 5,
        wake_word_aliases: Optional[Sequence[str]] = None,
        initial_prompt: str = "Dhatri.",
        event_callback: Optional[Callable[[str, str], None]] = None,
        whisper_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.model_size = model_size
        self.models_dir = models_dir or os.path.join(base_dir, "models")
        self.sample_rate = sample_rate
        self.timeout_sec = max(1.0, float(timeout_sec))
        self.max_load_failures = max(1, int(max_load_failures))
        self.wake_word_aliases = tuple(wake_word_aliases or ())
        self.initial_prompt = initial_prompt
        self._event_callback = event_callback
        self._whisper_factory = whisper_factory or WhisperModel

        self._lock = threading.Lock()
        self._model: Any = None
        self._status = ModelStatus.NOT_LOADED
        self._load_failures = 0
        self._executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="dhatri-stt"
        )

    @property
    def status(self) -> ModelStatus:
        with self._lock:
            return self._status

    @property
    def is_ready(self) -> bool:
        with self._lock:
            return self._status == ModelStatus.LOADED and self._model is not None

    def _emit(self, msg_type: str, value: str) -> None:
        if self._event_callback:
            self._event_callback(msg_type, value)

    def load_model_async(self) -> None:
        """Start background Whisper model loading if not already loaded or permanently failed."""
        with self._lock:
            if self._status in (
                ModelStatus.LOADING,
                ModelStatus.LOADED,
                ModelStatus.PERMANENTLY_FAILED,
            ):
                return
            self._status = ModelStatus.LOADING

        threading.Thread(
            target=self._load_model_worker, daemon=True, name="dhatri-stt-loader"
        ).start()

    def _load_model_worker(self) -> None:
        try:
            model_target = resolve_whisper_model_path(self.model_size, self.models_dir)
            if model_target != self.model_size:
                loaded = self._whisper_factory(
                    model_target, device="cpu", compute_type="int8"
                )
            else:
                try:
                    loaded = self._whisper_factory(
                        self.model_size,
                        device="cpu",
                        compute_type="int8",
                        download_root=self.models_dir,
                        local_files_only=True,
                    )
                except Exception as exc:
                    print(
                        f"[Dhatri Listen] Offline Whisper load failed ({exc}); "
                        "retrying with download_root...",
                        flush=True,
                    )
                    loaded = self._whisper_factory(
                        self.model_size,
                        device="cpu",
                        compute_type="int8",
                        download_root=self.models_dir,
                    )

            with self._lock:
                self._model = loaded
                self._status = ModelStatus.LOADED
            print(
                "\n[System] Whisper AI Model finished loading in the background!",
                flush=True,
            )
        except Exception as exc:
            with self._lock:
                self._model = None
                self._load_failures += 1
                if self._load_failures >= self.max_load_failures:
                    self._status = ModelStatus.PERMANENTLY_FAILED
                    perm_msg = (
                        "Speech-to-text engine failed to load permanently. "
                        "Voice commands unavailable — please type your command."
                    )
                else:
                    self._status = ModelStatus.FAILED
                    perm_msg = None
            print(f"[Dhatri Listen] Whisper model load error: {exc}", flush=True)
            if perm_msg:
                self._emit("ERROR", perm_msg)

    def _wait_for_model(self, wait_limit_sec: float = 15.0) -> Any:
        """Wait briefly for in-flight model load inside background executor thread."""
        status = self.status
        if status == ModelStatus.FAILED or status == ModelStatus.NOT_LOADED:
            self.load_model_async()

        deadline = time.monotonic() + wait_limit_sec
        while time.monotonic() < deadline:
            with self._lock:
                if self._status == ModelStatus.LOADED and self._model is not None:
                    return self._model
                if self._status in (
                    ModelStatus.FAILED,
                    ModelStatus.PERMANENTLY_FAILED,
                ):
                    return None
            time.sleep(0.1)
        return None

    def start_transcription(self, audio_chunks: List[bytes]) -> Future:
        """Submit audio chunks to background executor and return Future[(text, was_error)]."""
        if not audio_chunks:
            fut: Future = Future()
            fut.set_result(("", False))
            return fut

        status = self.status
        if status == ModelStatus.PERMANENTLY_FAILED:
            self._emit(
                "WARN",
                "Speech-to-text is unavailable. Please type your command instead.",
            )
            fut = Future()
            fut.set_result(("", True))
            return fut

        if status in (ModelStatus.NOT_LOADED, ModelStatus.FAILED):
            self.load_model_async()

        return self._executor.submit(self._transcribe_sync, list(audio_chunks))

    def _prepare_audio(self, audio_chunks: List[bytes]) -> Tuple[Optional[np.ndarray], float]:
        raw_bytes = b"".join(audio_chunks)
        min_bytes = int(self.sample_rate * 0.3 * 2)
        if len(raw_bytes) < min_bytes:
            return None, 0.0

        pcm_i16 = np.frombuffer(raw_bytes, dtype=np.int16)
        duration_sec = len(pcm_i16) / float(self.sample_rate)
        conditioned = condition_full_clip(pcm_i16, sample_rate=self.sample_rate)
        audio_f32 = conditioned.astype(np.float32) / 32768.0

        rms = float(np.sqrt(np.mean(np.square(audio_f32))))
        if rms > 0.005:
            gain = min(0.15 / rms, 8.0)
            audio_f32 = np.clip(audio_f32 * gain, -1.0, 1.0)
        return audio_f32, duration_sec

    def _transcribe_sync(self, audio_chunks: List[bytes]) -> Tuple[str, bool]:
        model = self._wait_for_model(wait_limit_sec=min(self.timeout_sec, 15.0))
        if model is None:
            print("[Dhatri Listen] Whisper model unavailable for transcription.", flush=True)
            return "", True

        audio_f32, duration_sec = self._prepare_audio(audio_chunks)
        if audio_f32 is None:
            return "", False

        print("\nTranscribing...", flush=True)
        try:
            segments, info = model.transcribe(
                audio_f32,
                beam_size=2,
                language="en",
                initial_prompt=self.initial_prompt,
                condition_on_previous_text=False,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 400},
            )
            lang_prob = float(getattr(info, "language_probability", 1.0))
            if lang_prob < 0.5:
                print(
                    f" [Filtered: low language probability ({lang_prob:.2f})]",
                    flush=True,
                )
                return "", False

            parts = []
            for segment in segments:
                if getattr(segment, "no_speech_prob", 0.0) > 0.85:
                    continue
                parts.append(segment.text)

            final_text = " ".join(p.strip() for p in parts if p.strip()).strip()
            if not final_text:
                print(" [Filtered: empty transcription]", flush=True)
                return "", False

            cleaned_prompt = clean_transcribed_prompt(
                final_text, extra_wake_words=self.wake_word_aliases
            )
            if not cleaned_prompt:
                print(
                    f" [Wake word detected ('{final_text}') with no follow-up command]",
                    flush=True,
                )
                return "", False

            if is_hallucination(cleaned_prompt, duration_sec):
                print(
                    f" [Filtered Whisper hallucination: '{cleaned_prompt}']",
                    flush=True,
                )
                return "", False

            print(f"[YOU]: {cleaned_prompt}", flush=True)
            return cleaned_prompt, False
        except Exception as exc:
            print(f"[Dhatri Listen] Transcription error: {exc}", flush=True)
            return "", True

    def shutdown(self) -> None:
        """Release transcription executor cleanly."""
        self._executor.shutdown(wait=False)
