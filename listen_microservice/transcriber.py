"""Thread-safe Faster-Whisper wrapper with VRAM-aware CUDA selection, multilingual & slang support."""

from __future__ import annotations

import gc
import json
import os
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from faster_whisper import WhisperModel

from listen_microservice.wake_word_detector import condition_full_clip

ALWAYS_HALLUCINATIONS = {
    "thanks for watching",
    "thank you for watching",
    "thank you for listening",
    "please subscribe",
    "subscribe to my channel",
    "see you next time",
}

CONTEXTUAL_HALLUCINATIONS = {
    "you",
    "thank you",
    "bye",
}

# Backwards-compatible union exported for tests / callers inspecting HALLUCINATIONS.
HALLUCINATIONS = ALWAYS_HALLUCINATIONS | CONTEXTUAL_HALLUCINATIONS

_DEFAULT_WAKE_WORDS = (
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
    "alexa",
)

_GREETING_PREFIXES = (
    "hey|ok|okay|hi|hello|dear|హే|అరే|ఓకే|హలో|हे|अरे|ओके|हेलो"
)

SUPPORTED_STT_LANGUAGES = ("en", "te", "hi")
_DEFAULT_SLANG_LEXICON_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "slang_lexicon.json"
)

# Whitespace-delimited token loop check preserves Telugu/Devanagari combining marks.
_REPETITION_RE = re.compile(
    r"(?:^|\s)([^\s.,!?;:\u0964]+)(?:\s+\1){2,}(?=$|\s|[.,!?;:\u0964])",
    re.IGNORECASE,
)

_FALLBACK_MODEL_REPOS: Dict[str, str] = {
    "tiny.en": "Systran/faster-whisper-tiny.en",
    "tiny": "Systran/faster-whisper-tiny",
    "base.en": "Systran/faster-whisper-base.en",
    "base": "Systran/faster-whisper-base",
    "small.en": "Systran/faster-whisper-small.en",
    "small": "Systran/faster-whisper-small",
    "medium.en": "Systran/faster-whisper-medium.en",
    "medium": "Systran/faster-whisper-medium",
    "large-v1": "Systran/faster-whisper-large-v1",
    "large-v2": "Systran/faster-whisper-large-v2",
    "large-v3": "Systran/faster-whisper-large-v3",
    "large": "Systran/faster-whisper-large-v3",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}


class ModelStatus(str, Enum):
    """Lifecycle states of the Faster-Whisper model."""

    NOT_LOADED = "NOT_LOADED"
    LOADING = "LOADING"
    LOADED = "LOADED"
    FAILED = "FAILED"
    PERMANENTLY_FAILED = "PERMANENTLY_FAILED"


def normalize_stt_languages(languages: Optional[Sequence[str]]) -> Tuple[str, ...]:
    """Normalize configured STT language codes while preserving order."""
    if not languages:
        return ("en", "te")
    cleaned: List[str] = []
    for raw in languages:
        code = str(raw or "").strip().lower()
        if code in SUPPORTED_STT_LANGUAGES and code not in cleaned:
            cleaned.append(code)
    return tuple(cleaned) if cleaned else ("en", "te")


def load_slang_lexicon(
    lexicon_path: Optional[str] = None,
    languages: Optional[Sequence[str]] = None,
) -> Tuple[Tuple[str, ...], Tuple[Tuple[re.Pattern[str], str], ...]]:
    """Load language-scoped Gen-Z / Tenglish / Hinglish hotwords and post-ASR rules."""
    path = lexicon_path or _DEFAULT_SLANG_LEXICON_PATH
    if not os.path.isfile(path):
        return (), ()
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except Exception as exc:
        print(
            f"[Dhatri Listen] Could not load slang lexicon ({exc}); continuing without it.",
            flush=True,
        )
        return (), ()

    raw_hotwords = data.get("hotwords") or []
    active_langs = set(normalize_stt_languages(languages)) if languages else {"en", "te", "hi"}
    selected_terms: List[str] = []

    if isinstance(raw_hotwords, dict):
        # Prioritize active Indic terms before general slang so nothing is truncated.
        bucket_order = ["common"]
        if "te" in active_langs:
            bucket_order.append("te")
        if "hi" in active_langs:
            bucket_order.append("hi")
        bucket_order.append("en_slang")
        for bucket in bucket_order:
            for term in raw_hotwords.get(bucket) or []:
                clean = str(term).strip()
                if clean:
                    selected_terms.append(clean)
    else:
        for term in raw_hotwords:
            clean = str(term).strip()
            if clean:
                selected_terms.append(clean)

    rules: List[Tuple[re.Pattern[str], str]] = []
    for entry in data.get("post_replacements") or []:
        if not isinstance(entry, dict):
            continue
        pattern = str(entry.get("pattern") or "").strip()
        replacement = str(entry.get("replacement") or "")
        if not pattern:
            continue
        try:
            rules.append((re.compile(pattern, re.IGNORECASE), replacement))
        except re.error:
            continue
    return tuple(selected_terms), tuple(rules)


def apply_slang_normalization(
    text: str,
    rules: Sequence[Tuple[re.Pattern[str], str]],
) -> str:
    """Apply conservative post-ASR slang phrase fixes while keeping spacing clean."""
    if not text or not rules:
        return text
    updated = text
    for pattern, replacement in rules:
        updated = pattern.sub(replacement, updated)
    return re.sub(r"\s{2,}", " ", updated).strip()


def build_hotwords_string(
    base_hotwords: Sequence[str],
    custom_hotwords: Optional[Sequence[str]] = None,
    wake_word_aliases: Optional[Sequence[str]] = None,
    *,
    max_terms: int = 80,
) -> str:
    """Build a bounded hotwords hint string prioritizing custom & active-language terms."""
    primary_wake = (wake_word_aliases[:1] if wake_word_aliases else ())
    merged: List[str] = []
    seen = set()
    for group in (primary_wake, custom_hotwords or (), base_hotwords):
        for term in group:
            clean = str(term or "").strip()
            low = clean.lower()
            if clean and low not in seen:
                seen.add(low)
                merged.append(clean)
            if len(merged) >= max_terms:
                return ", ".join(merged)
    return ", ".join(merged)


def build_multilingual_prompt(
    wake_word_display: str,
    languages: Sequence[str],
    slang_enabled: bool = True,
) -> str:
    """Create a concise decoding style prompt covering configured languages and slang."""
    lead = (wake_word_display or "Dhatri").strip().rstrip(".") or "Dhatri"
    langs = set(languages or ("en",))
    has_te = "te" in langs
    has_hi = "hi" in langs

    if has_te and has_hi:
        base = f"{lead}. Casual English, Telugu, Hindi, Tenglish, Hinglish conversation"
    elif has_te:
        base = f"{lead}. Casual English, Telugu, Tenglish conversation"
    elif has_hi:
        base = f"{lead}. Casual English, Hindi, Hinglish conversation"
    else:
        base = f"{lead}. Casual English conversation"

    if slang_enabled:
        extras = ["rizz", "no cap", "delulu", "lowkey", "sus", "cooked", "fr", "ngl"]
        if has_te:
            extras.extend(["repu", "eeroju", "enti"])
        if has_hi:
            extras.extend(["kal", "aaj", "bhai"])
        return f"{base} with modern slang: {', '.join(extras)}."
    return f"{base}."


def _get_whisper_repo_id(model_size: str) -> str:
    """Resolve a Faster-Whisper model alias to its HuggingFace repo id."""
    if "/" in model_size:
        return model_size
    try:
        from faster_whisper.utils import _MODELS

        if model_size in _MODELS:
            return str(_MODELS[model_size])
    except Exception:
        pass
    return _FALLBACK_MODEL_REPOS.get(model_size, f"Systran/faster-whisper-{model_size}")


def _find_snapshot_in_hub_root(hub_root: str, repo_id: str) -> Optional[str]:
    """Return a valid snapshot directory containing ``model.bin`` inside a HF cache root."""
    if not hub_root or not os.path.isdir(hub_root):
        return None
    cache_dir_name = f"models--{repo_id.replace('/', '--')}"
    snapshots_dir = os.path.join(hub_root, cache_dir_name, "snapshots")
    if not os.path.isdir(snapshots_dir):
        return None
    for entry in os.listdir(snapshots_dir):
        cand = os.path.join(snapshots_dir, entry)
        if os.path.isdir(cand) and os.path.isfile(os.path.join(cand, "model.bin")):
            return cand
    return None


def resolve_whisper_model_path(model_size: str, models_dir: str) -> str:
    """Return local HuggingFace snapshot directory if cached for offline loading."""
    if os.path.isdir(model_size) and os.path.isfile(os.path.join(model_size, "model.bin")):
        return model_size

    repo_id = _get_whisper_repo_id(model_size)
    local_hit = _find_snapshot_in_hub_root(models_dir, repo_id)
    if local_hit:
        return local_hit

    default_hf_hub = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
    hf_hit = _find_snapshot_in_hub_root(default_hf_hub, repo_id)
    if hf_hit:
        return hf_hit

    return model_size


def is_whisper_model_cached(model_size: str, models_dir: str) -> bool:
    """Return True if ``model_size`` has a local snapshot with ``model.bin``."""
    resolved = resolve_whisper_model_path(model_size, models_dir)
    return resolved != model_size or (
        os.path.isdir(resolved) and os.path.isfile(os.path.join(resolved, "model.bin"))
    )


def _is_offline_mode_env() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes")


def _probe_cuda_free_vram_mb() -> Tuple[bool, int]:
    """Return (cuda_available, free_vram_mb) safely without raising."""
    try:
        import ctranslate2

        if int(ctranslate2.get_cuda_device_count()) <= 0:
            return False, 0
    except Exception:
        return False, 0

    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            free_b, _total_b = torch.cuda.mem_get_info(0)
            return True, int(free_b // (1024 * 1024))
    except Exception:
        pass
    return True, 0


def select_stt_runtime(
    *,
    stt_profile: Optional[str],
    model_size: str,
    models_dir: str,
    languages: Sequence[str],
    stt_device: str = "auto",
    stt_compute_type: str = "int8",
    vram_min_turbo_mb: int = 1900,
    vram_min_small_mb: int = 850,
    cuda_probe_fn: Optional[Callable[[], Tuple[bool, int]]] = None,
) -> Tuple[str, str, str]:
    """Select (model_size, device, compute_type) honoring VRAM headroom and offline cache."""
    if stt_profile is None:
        device = "cpu" if stt_device == "auto" else stt_device
        compute = "int8" if device == "cpu" else stt_compute_type
        return model_size, device, compute

    profile = str(stt_profile or "auto").strip().lower()
    offline = _is_offline_mode_env()
    needs_multilingual = any(lang != "en" for lang in languages)
    cuda_ok, free_mb = (cuda_probe_fn or _probe_cuda_free_vram_mb)()
    allow_cuda = cuda_ok and stt_device != "cpu"

    def _can_use(candidate: str) -> bool:
        return (not offline) or is_whisper_model_cached(candidate, models_dir)

    if profile == "cpu_fast":
        if needs_multilingual and _can_use("small") and model_size == "small":
            return "small", "cpu", "int8"
        if _can_use("base.en"):
            return "base.en", "cpu", "int8"
        return model_size, "cpu", "int8"

    if profile == "turbo_gpu":
        if allow_cuda and _can_use("large-v3-turbo"):
            return "large-v3-turbo", "cuda", stt_compute_type
        if allow_cuda and _can_use("small"):
            return "small", "cuda", stt_compute_type

    elif profile == "balanced_gpu":
        if allow_cuda and _can_use("small"):
            return "small", "cuda", stt_compute_type

    elif profile == "auto":
        if allow_cuda:
            if free_mb >= int(vram_min_turbo_mb) and _can_use("large-v3-turbo"):
                return "large-v3-turbo", "cuda", stt_compute_type
            if free_mb >= int(vram_min_small_mb) and _can_use("small"):
                return "small", "cuda", stt_compute_type
            if free_mb >= 450 and _can_use("base"):
                return "base", "cuda", stt_compute_type
            if free_mb >= 400 and not needs_multilingual and _can_use("base.en"):
                return "base.en", "cuda", stt_compute_type

    cpu_candidates = (
        ("small", "base", "base.en")
        if needs_multilingual
        else ("base.en", "small", "base")
    )
    for cand in cpu_candidates:
        if _can_use(cand):
            return cand, "cpu", "int8"
    return model_size, "cpu", "int8"


def clean_transcribed_prompt(
    text: str, extra_wake_words: Optional[Sequence[str]] = None
) -> str:
    """
    Strip leading wake words/variants (including Indic greetings) and capitalize ASCII text.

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
        rf"^\s*(?:(?:{_GREETING_PREFIXES})[,;\s]+)?(?:{escaped})(?:[\s,\.!\?:;\-\u2014\u2013\u0964]+|$)",
        re.IGNORECASE,
    )

    match = wake_pattern.match(cleaned)
    if match:
        cleaned = cleaned[match.end() :].strip()

    cleaned = re.sub(r"^[,\.!\?:;\s\-_\u2014\u2013\u0964]+", "", cleaned).strip()
    if cleaned and "a" <= cleaned[0] <= "z":
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned


def is_hallucination(
    text: str,
    duration_sec: float,
    avg_no_speech_prob: Optional[float] = None,
) -> bool:
    """Detect common Whisper silence artifacts, token loops, and length anomalies."""
    if not text or not text.strip():
        return True

    normalized = text.lower().strip().rstrip(".!?\u0964")
    if normalized in ALWAYS_HALLUCINATIONS:
        return True

    if normalized in CONTEXTUAL_HALLUCINATIONS:
        # Preserve genuine short commands like "thank you" / "bye" when speech confidence is solid.
        if avg_no_speech_prob is None:
            return True
        if duration_sec < 0.8 or float(avg_no_speech_prob) > 0.60:
            return True

    if _REPETITION_RE.search(normalized):
        return True

    if duration_sec < 5.0 and len(text.split()) > 200:
        return True

    return False


def _collect_segments(segments: Any) -> Tuple[str, float, float]:
    """Filter silent segments and return (joined_text, mean_no_speech_prob, mean_avg_logprob)."""
    parts: List[str] = []
    no_speech_vals: List[float] = []
    logprob_vals: List[float] = []
    for segment in segments:
        nsp = float(getattr(segment, "no_speech_prob", 0.0))
        if nsp > 0.85:
            continue
        txt = str(getattr(segment, "text", "") or "").strip()
        if not txt:
            continue
        parts.append(txt)
        no_speech_vals.append(nsp)
        logprob_vals.append(float(getattr(segment, "avg_logprob", -0.2)))

    joined = " ".join(parts).strip()
    mean_nsp = float(np.mean(no_speech_vals)) if no_speech_vals else 1.0
    mean_lp = float(np.mean(logprob_vals)) if logprob_vals else -5.0
    return joined, mean_nsp, mean_lp


def _release_cuda_cache() -> None:
    """Release unused PyTorch/CUDA allocator cache safely."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


class Transcriber:
    """Manages Faster-Whisper loading, VRAM-aware CUDA selection, multilingual decoding, and cleanup."""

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
        *,
        stt_profile: Optional[str] = None,
        stt_languages: Optional[Sequence[str]] = None,
        stt_device: str = "auto",
        stt_compute_type: str = "int8",
        stt_vram_min_turbo_mb: int = 1900,
        stt_vram_min_small_mb: int = 850,
        stt_multilingual_per_segment: bool = True,
        stt_without_timestamps: bool = True,
        stt_slang_hotwords_enabled: bool = True,
        stt_custom_hotwords: Optional[Sequence[str]] = None,
        slang_lexicon_path: Optional[str] = None,
        load_wait_sec: float = 25.0,
        cuda_probe_fn: Optional[Callable[[], Tuple[bool, int]]] = None,
    ) -> None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.model_size = model_size
        self.models_dir = models_dir or os.path.join(base_dir, "models")
        self.sample_rate = sample_rate
        self.timeout_sec = max(1.0, float(timeout_sec))
        self.load_wait_sec = max(self.timeout_sec, float(load_wait_sec))
        self.max_load_failures = max(1, int(max_load_failures))
        self.wake_word_aliases = tuple(wake_word_aliases or ())
        self._event_callback = event_callback
        self._whisper_factory = whisper_factory or WhisperModel
        self._cuda_probe_fn = cuda_probe_fn

        self.stt_profile = stt_profile
        if stt_languages is not None:
            self.languages = normalize_stt_languages(stt_languages)
        elif stt_profile is None and model_size.endswith(".en"):
            self.languages = ("en",)
        else:
            self.languages = ("en", "te")

        self.stt_device = str(stt_device or "auto").strip().lower()
        self.stt_compute_type = str(stt_compute_type or "int8").strip().lower()
        self.stt_vram_min_turbo_mb = int(stt_vram_min_turbo_mb)
        self.stt_vram_min_small_mb = int(stt_vram_min_small_mb)
        self.multilingual_per_segment = bool(stt_multilingual_per_segment)
        self.without_timestamps = bool(stt_without_timestamps)
        self.slang_hotwords_enabled = bool(stt_slang_hotwords_enabled)
        self.custom_hotwords = tuple(stt_custom_hotwords or ())

        lex_hotwords, lex_rules = load_slang_lexicon(
            slang_lexicon_path, languages=self.languages
        )
        self._slang_rules = lex_rules if self.slang_hotwords_enabled else ()
        self.hotwords_text = (
            build_hotwords_string(
                lex_hotwords,
                self.custom_hotwords,
                self.wake_word_aliases,
            )
            if self.slang_hotwords_enabled
            else ""
        )

        if initial_prompt and len(initial_prompt.split()) > 3:
            self.initial_prompt = initial_prompt
        elif stt_profile is not None or len(self.languages) > 1 or self.slang_hotwords_enabled:
            lead = (initial_prompt or "Dhatri.").strip().rstrip(".") or "Dhatri"
            self.initial_prompt = build_multilingual_prompt(
                lead, self.languages, self.slang_hotwords_enabled
            )
        else:
            self.initial_prompt = initial_prompt

        self.active_model_size = model_size
        self.active_device = "cpu"
        self.active_compute_type = "int8"
        self.last_detected_language = self.languages[0] if self.languages else "en"

        self._lock = threading.Lock()
        self._shutdown_flag = False
        self._model: Any = None
        self._status = ModelStatus.NOT_LOADED
        self._load_failures = 0
        # Serialize STT inferences so timed-out requests never stack on 4 GB VRAM.
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="dhatri-stt"
        )

    @property
    def status(self) -> ModelStatus:
        with self._lock:
            return self._status

    @property
    def is_ready(self) -> bool:
        with self._lock:
            return self._status == ModelStatus.LOADED and self._model is not None

    @property
    def is_loading(self) -> bool:
        with self._lock:
            return self._status == ModelStatus.LOADING

    def _emit(self, msg_type: str, value: str) -> None:
        if self._event_callback:
            self._event_callback(msg_type, value)

    def load_model_async(self) -> None:
        """Start background Whisper model loading if not already loaded or permanently failed."""
        with self._lock:
            if self._shutdown_flag or self._status in (
                ModelStatus.LOADING,
                ModelStatus.LOADED,
                ModelStatus.PERMANENTLY_FAILED,
            ):
                return
            self._status = ModelStatus.LOADING

        threading.Thread(
            target=self._load_model_worker, daemon=True, name="dhatri-stt-loader"
        ).start()

    def _instantiate_whisper(self, target_size: str, device: str, compute_type: str) -> Any:
        model_target = resolve_whisper_model_path(target_size, self.models_dir)
        if model_target != target_size:
            return self._whisper_factory(
                model_target, device=device, compute_type=compute_type
            )
        try:
            return self._whisper_factory(
                target_size,
                device=device,
                compute_type=compute_type,
                download_root=self.models_dir,
                local_files_only=True,
            )
        except Exception as exc:
            if _is_offline_mode_env():
                raise
            print(
                f"[Dhatri Listen] Offline Whisper load failed ({exc}); "
                "retrying with download_root...",
                flush=True,
            )
            return self._whisper_factory(
                target_size,
                device=device,
                compute_type=compute_type,
                download_root=self.models_dir,
            )

    def _load_model_worker(self) -> None:
        try:
            chosen_model, chosen_device, chosen_compute = select_stt_runtime(
                stt_profile=self.stt_profile,
                model_size=self.model_size,
                models_dir=self.models_dir,
                languages=self.languages,
                stt_device=self.stt_device,
                stt_compute_type=self.stt_compute_type,
                vram_min_turbo_mb=self.stt_vram_min_turbo_mb,
                vram_min_small_mb=self.stt_vram_min_small_mb,
                cuda_probe_fn=self._cuda_probe_fn,
            )
            try:
                loaded = self._instantiate_whisper(
                    chosen_model, chosen_device, chosen_compute
                )
            except Exception as cuda_exc:
                if chosen_device == "cuda" and self.stt_device == "auto":
                    print(
                        f"[Dhatri Listen] CUDA STT load failed ({cuda_exc}); "
                        "falling back to CPU int8...",
                        flush=True,
                    )
                    fallback_model = (
                        "base.en"
                        if _is_offline_mode_env()
                        and not is_whisper_model_cached(chosen_model, self.models_dir)
                        else chosen_model
                    )
                    chosen_model, chosen_device, chosen_compute = fallback_model, "cpu", "int8"
                    loaded = self._instantiate_whisper(
                        chosen_model, chosen_device, chosen_compute
                    )
                else:
                    raise

            with self._lock:
                if self._shutdown_flag:
                    del loaded
                    if chosen_device == "cuda":
                        _release_cuda_cache()
                    return
                self._model = loaded
                self.active_model_size = chosen_model
                self.active_device = chosen_device
                self.active_compute_type = chosen_compute
                self._status = ModelStatus.LOADED
            print(
                f"\n[System] Whisper STT ready: '{chosen_model}' on {chosen_device.upper()} ({chosen_compute}).",
                flush=True,
            )
            self._emit("DIAG_REFRESH", "model_loaded")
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

    def _wait_for_model(
        self,
        wait_limit_sec: float = 25.0,
        cancel_event: Optional[threading.Event] = None,
    ) -> Any:
        """Wait for in-flight model load inside background executor thread."""
        status = self.status
        if status in (ModelStatus.FAILED, ModelStatus.NOT_LOADED):
            self.load_model_async()

        deadline = time.monotonic() + wait_limit_sec
        while time.monotonic() < deadline:
            if self._shutdown_flag or (cancel_event and cancel_event.is_set()):
                return None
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

    def start_transcription(
        self,
        audio_chunks: List[bytes],
        cancel_event: Optional[threading.Event] = None,
    ) -> Future:
        """Submit audio chunks to serialized executor and return Future[(text, was_error)]."""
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

        return self._executor.submit(
            self._transcribe_sync, list(audio_chunks), cancel_event
        )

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

    def _pick_allowed_language(self, info: Any) -> str:
        """Pick the highest-probability configured language from TranscriptionInfo."""
        all_probs = getattr(info, "all_language_probs", None) or ()
        allowed = set(self.languages)
        best_lang = self.languages[0] if self.languages else "en"
        best_prob = -1.0
        for code, prob in all_probs:
            norm_code = str(code or "").strip().lower()
            if norm_code in allowed and float(prob) > best_prob:
                best_lang = norm_code
                best_prob = float(prob)
        return best_lang

    def _build_transcribe_kwargs(
        self,
        *,
        forced_language: Optional[str],
        duration_sec: float,
    ) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "beam_size": 2,
            "initial_prompt": self.initial_prompt,
            "condition_on_previous_text": False,
            "vad_filter": True,
            "vad_parameters": {"min_silence_duration_ms": 400},
        }
        if self.without_timestamps and duration_sec <= 28.0:
            kwargs["without_timestamps"] = True
        if self.hotwords_text:
            kwargs["hotwords"] = self.hotwords_text

        is_en_only_model = self.active_model_size.endswith(".en")
        if is_en_only_model or forced_language is not None:
            kwargs["language"] = "en" if is_en_only_model else forced_language
            return kwargs

        if len(self.languages) == 1:
            kwargs["language"] = self.languages[0]
            return kwargs

        kwargs["language"] = None
        kwargs["language_detection_threshold"] = 0.35
        if self.multilingual_per_segment and duration_sec > 28.0:
            kwargs["multilingual"] = True
        return kwargs

    def _transcribe_sync(
        self,
        audio_chunks: List[bytes],
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[str, bool]:
        if cancel_event and cancel_event.is_set():
            return "", False

        model = self._wait_for_model(
            wait_limit_sec=self.load_wait_sec,
            cancel_event=cancel_event,
        )
        if model is None:
            if cancel_event and cancel_event.is_set():
                return "", False
            print("[Dhatri Listen] Whisper model unavailable for transcription.", flush=True)
            return "", True

        if cancel_event and cancel_event.is_set():
            return "", False

        audio_f32, duration_sec = self._prepare_audio(audio_chunks)
        if audio_f32 is None:
            return "", False

        print("\nTranscribing...", flush=True)
        try:
            is_multilingual_mode = (
                len(self.languages) > 1 and not self.active_model_size.endswith(".en")
            )
            kwargs = self._build_transcribe_kwargs(
                forced_language=None,
                duration_sec=duration_sec,
            )
            segments, info = model.transcribe(audio_f32, **kwargs)
            detected_lang = str(getattr(info, "language", "en") or "en").strip().lower()
            lang_prob = float(getattr(info, "language_probability", 1.0))

            if is_multilingual_mode and detected_lang not in self.languages:
                best_allowed = self._pick_allowed_language(info)
                retry_kwargs = self._build_transcribe_kwargs(
                    forced_language=best_allowed,
                    duration_sec=duration_sec,
                )
                segments, info = model.transcribe(audio_f32, **retry_kwargs)
                detected_lang = best_allowed
                lang_prob = float(getattr(info, "language_probability", 1.0))

            min_lang_prob = 0.20 if is_multilingual_mode else 0.40
            if lang_prob < min_lang_prob:
                print(
                    f" [Filtered: low language probability ({detected_lang}:{lang_prob:.2f})]",
                    flush=True,
                )
                return "", False

            final_text, mean_nsp, mean_lp = _collect_segments(segments)

            # Single alternate-language retry on short low-confidence code-switched clips.
            vad_speech_sec = float(getattr(info, "duration_after_vad", duration_sec))
            should_retry_alt = (
                (final_text and mean_lp < -1.15)
                or ((not final_text) and vad_speech_sec > 0.35)
            )
            if (
                is_multilingual_mode
                and duration_sec < 3.5
                and should_retry_alt
                and not (cancel_event and cancel_event.is_set())
            ):
                alt_candidates = [lang for lang in self.languages if lang != detected_lang]
                if alt_candidates:
                    alt_lang = alt_candidates[0]
                    alt_kwargs = self._build_transcribe_kwargs(
                        forced_language=alt_lang,
                        duration_sec=duration_sec,
                    )
                    alt_segments, _alt_info = model.transcribe(audio_f32, **alt_kwargs)
                    alt_text, alt_nsp, alt_lp = _collect_segments(alt_segments)
                    if alt_text and ((not final_text) or alt_lp > mean_lp + 0.15):
                        final_text, mean_nsp, mean_lp = alt_text, alt_nsp, alt_lp
                        detected_lang = alt_lang

            self.last_detected_language = detected_lang
            if not final_text:
                print(" [Filtered: empty transcription]", flush=True)
                return "", False

            cleaned_prompt = clean_transcribed_prompt(
                final_text, extra_wake_words=self.wake_word_aliases
            )
            if self._slang_rules:
                cleaned_prompt = apply_slang_normalization(cleaned_prompt, self._slang_rules)

            if not cleaned_prompt:
                print(
                    f" [Wake word detected ('{final_text}') with no follow-up command]",
                    flush=True,
                )
                return "", False

            if is_hallucination(cleaned_prompt, duration_sec, avg_no_speech_prob=mean_nsp):
                print(
                    f" [Filtered Whisper hallucination: '{cleaned_prompt}']",
                    flush=True,
                )
                return "", False

            print(f"[YOU ({detected_lang})]: {cleaned_prompt}", flush=True)
            return cleaned_prompt, False
        except Exception as exc:
            print(f"[Dhatri Listen] Transcription error: {exc}", flush=True)
            return "", True

    def shutdown(self) -> None:
        """Release transcription executor and free GPU VRAM immediately."""
        with self._lock:
            self._shutdown_flag = True
            was_cuda = self.active_device == "cuda"
            self._model = None
            if self._status != ModelStatus.PERMANENTLY_FAILED:
                self._status = ModelStatus.NOT_LOADED
        self._executor.shutdown(wait=False, cancel_futures=True)
        if was_cuda:
            _release_cuda_cache()
