"""Hardware-aware resource governor for Dhatri Brain.

Monitors host RAM, CUDA VRAM, Ollama running-model residency, and sibling
microservice state (Vision, Speak, Listen) so LLM selection, context window,
thinking mode, and CPU thread counts stay safely within the 4 GB RTX 3050 /
16 GB RAM envelope.
"""

from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

# Ordered candidate preferences per hardware profile (most desirable first)
_PROFILE_MODELS: dict[str, tuple[str, ...]] = {
    "eco": (
        "qwen3:1.7b",
        "qwen2.5:1.5b",
        "gemma3:1b",
        "llama3.2:1b",
        "qwen2.5:3b",
        "qwen3:4b",
    ),
    "balanced": (
        "qwen2.5:3b",
        "qwen3:1.7b",
        "llama3.2:3b",
        "qwen2.5:1.5b",
        "qwen3:4b",
    ),
    "quality": (
        "qwen3:4b",
        "qwen2.5:3b",
        "llama3.2:3b",
        "qwen3:1.7b",
        "qwen2.5:1.5b",
    ),
    "cpu": (
        "qwen3:1.7b",
        "qwen2.5:1.5b",
        "gemma3:1b",
        "llama3.2:1b",
        "qwen2.5:3b",
        "qwen3:4b",
    ),
}

_THINKING_MODEL_PREFIXES = ("qwen3", "deepseek-r1", "qwq")

_QUERY_PREDICT_CAPS: dict[str, int] = {
    "conversational": 320,
    "visual": 320,
    "factual": 512,
    "analytical": 1024,
    "creative": 768,
}


@dataclass(frozen=True)
class HardwareSnapshot:
    """Point-in-time host and sibling microservice resource snapshot."""

    cpu_count: int
    ram_total_mb: float | None = None
    ram_free_mb: float | None = None
    cuda_available: bool = False
    vram_total_mb: float | None = None
    vram_free_mb: float | None = None
    vision_active: bool = False
    tts_muted: bool = False


@dataclass(frozen=True)
class RuntimePlan:
    """Per-turn Ollama execution plan tuned to current resource headroom."""

    profile: str
    model: str
    num_ctx: int
    num_predict: int
    keep_alive: str
    think: bool | None
    num_thread: int | None
    effective_free_vram_mb: float | None
    reason: str


def _query_system_ram_mb() -> tuple[float | None, float | None]:
    """Return (total_mb, free_mb) system RAM safely on Windows or Linux."""
    if os.name == "nt":
        try:
            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemStatus()
            stat.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                mb = 1024.0 * 1024.0
                return round(stat.ullTotalPhys / mb, 1), round(stat.ullAvailPhys / mb, 1)
        except Exception:
            return None, None

    try:
        info: dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as handle:
            for line in handle:
                key, _, val = line.partition(":")
                parts = val.strip().split()
                if parts and parts[0].isdigit():
                    info[key] = int(parts[0])
        if "MemTotal" in info and "MemAvailable" in info:
            return round(info["MemTotal"] / 1024.0, 1), round(info["MemAvailable"] / 1024.0, 1)
    except Exception:
        pass
    return None, None


def _query_cuda_vram_mb() -> tuple[bool, float | None, float | None]:
    """Return (cuda_available, total_mb, free_mb) without crashing in CPU setups."""
    try:
        import torch

        if not (torch.cuda.is_available() and torch.cuda.device_count() > 0):
            return False, None, None
        free_b, total_b = torch.cuda.mem_get_info(0)
        mb = 1024.0 * 1024.0
        return True, round(total_b / mb, 1), round(free_b / mb, 1)
    except Exception:
        return False, None, None


def _is_vision_active() -> bool:
    vms = sys.modules.get("vision_microservice.main_vision_service")
    if vms is None:
        return False
    try:
        return bool(vms.is_vision_active())
    except Exception:
        return False


def get_hardware_snapshot(tts_muted: bool | None = None) -> HardwareSnapshot:
    """Capture current CPU, RAM, VRAM, Vision, and TTS state."""
    ram_total, ram_free = _query_system_ram_mb()
    cuda_ok, vram_total, vram_free = _query_cuda_vram_mb()
    if tts_muted is None:
        try:
            from config_manager import config

            tts_muted = bool(config.get("voice", "is_muted", False))
        except Exception:
            tts_muted = False

    return HardwareSnapshot(
        cpu_count=os.cpu_count() or 4,
        ram_total_mb=ram_total,
        ram_free_mb=ram_free,
        cuda_available=cuda_ok,
        vram_total_mb=vram_total,
        vram_free_mb=vram_free,
        vision_active=_is_vision_active(),
        tts_muted=bool(tts_muted),
    )


def match_installed_model(target: str, installed_models: Sequence[str]) -> str | None:
    """Find the best exact or tag-matched model name in Ollama's installed list."""
    if not target or not installed_models:
        return None
    norm = target.strip().lower()
    for candidate in installed_models:
        if candidate.lower() == norm:
            return candidate
    if ":" not in norm:
        for candidate in installed_models:
            if candidate.lower() == f"{norm}:latest":
                return candidate
    target_base = norm.split(":")[0]
    for candidate in installed_models:
        if candidate.lower().split(":")[0] == target_base:
            return candidate
    return None


def is_thinking_capable(model_name: str) -> bool:
    """Return True if the model supports Ollama's `think` parameter / <think> mode."""
    low = (model_name or "").lower()
    return any(low.startswith(prefix) for prefix in _THINKING_MODEL_PREFIXES)


def _select_profile_name(
    configured_profile: str,
    snapshot: HardwareSnapshot,
    effective_free_vram_mb: float | None,
) -> tuple[str, str]:
    prof = (configured_profile or "auto").strip().lower()
    if prof in _PROFILE_MODELS:
        return prof, f"configured:{prof}"

    if not snapshot.cuda_available or effective_free_vram_mb is None:
        return "cpu", "auto:no_cuda"
    if effective_free_vram_mb < 1200.0:
        return "cpu", f"auto:low_vram({effective_free_vram_mb:.0f}MB)"
    if effective_free_vram_mb < 2300.0:
        return "eco", f"auto:tight_vram({effective_free_vram_mb:.0f}MB)"
    if effective_free_vram_mb < 3100.0:
        return "balanced", f"auto:balanced_vram({effective_free_vram_mb:.0f}MB)"
    return "quality", f"auto:high_vram({effective_free_vram_mb:.0f}MB)"


def _select_model(
    profile: str,
    brain_cfg: Mapping[str, Any],
    installed_models: Sequence[str],
    default_model: str,
) -> str:
    configured = str(brain_cfg.get("model", "auto") or "auto").strip()
    if configured.lower() != "auto":
        matched = match_installed_model(configured, installed_models)
        return matched or configured

    preferred = str(brain_cfg.get("preferred_model", "") or "").strip()
    fallback = str(brain_cfg.get("fallback_model", "") or "").strip()

    candidates: list[str] = []
    if profile in ("balanced", "quality") and preferred:
        candidates.append(preferred)
    if profile == "eco" and fallback:
        candidates.append(fallback)
    candidates.extend(_PROFILE_MODELS.get(profile, _PROFILE_MODELS["balanced"]))
    if fallback and fallback not in candidates:
        candidates.append(fallback)
    if preferred and preferred not in candidates:
        candidates.append(preferred)

    if installed_models:
        for cand in candidates:
            matched = match_installed_model(cand, installed_models)
            if matched:
                return matched
        return installed_models[0]

    return preferred or fallback or default_model


def _resolve_thinking(thinking_mode: str, model_name: str, query_type: str) -> bool | None:
    if not is_thinking_capable(model_name):
        return None
    mode = (thinking_mode or "auto").strip().lower()
    if mode == "off":
        return False
    if mode == "on":
        return True
    return query_type == "analytical"


def select_runtime_plan(
    brain_cfg: Mapping[str, Any],
    snapshot: HardwareSnapshot,
    installed_models: Sequence[str] = (),
    ollama_ps_models: Sequence[Mapping[str, Any]] = (),
    query_type: str = "conversational",
    default_model: str = "qwen3:4b",
) -> RuntimePlan:
    """Build a hardware-safe RuntimePlan factoring in VRAM, RAM, Vision, and Speak."""
    ollama_vram_mb = 0.0
    for item in ollama_ps_models:
        try:
            ollama_vram_mb += float(item.get("size_vram", 0) or 0) / (1024.0 * 1024.0)
        except (TypeError, ValueError):
            pass

    effective_free_vram_mb: float | None = None
    if snapshot.vram_free_mb is not None:
        effective_free_vram_mb = round(snapshot.vram_free_mb + ollama_vram_mb, 1)

    profile, reason = _select_profile_name(
        str(brain_cfg.get("resource_profile", "auto")),
        snapshot,
        effective_free_vram_mb,
    )
    model = _select_model(profile, brain_cfg, installed_models, default_model)

    cfg_ctx = int(brain_cfg.get("num_ctx", 2048) or 2048)
    profile_ctx_caps = {
        "cpu": 1536,
        "eco": 2048,
        "balanced": 2048 if snapshot.vision_active else 3072,
        "quality": 3072 if snapshot.vision_active else 4096,
    }
    num_ctx = max(1024, min(cfg_ctx if str(brain_cfg.get("resource_profile", "auto")) != "auto" else 4096,
                           profile_ctx_caps.get(profile, 2048)))
    if str(brain_cfg.get("resource_profile", "auto")) == "auto" and cfg_ctx < num_ctx:
        # Honor lower user cap, but allow profile cap when user left default 2048 on balanced/eco
        num_ctx = min(num_ctx, max(cfg_ctx, 2048))

    num_predict = _QUERY_PREDICT_CAPS.get(query_type, 384)
    if profile == "cpu":
        num_predict = min(num_predict, 320)

    keep_alive = "2m" if snapshot.vision_active else str(brain_cfg.get("keep_alive", "2m") or "2m")
    think = _resolve_thinking(str(brain_cfg.get("thinking_mode", "auto")), model, query_type)

    # Leave half the logical CPU cores free for Faster-Whisper, OpenWakeWord, SCRFD/ArcFace, and GUI
    num_thread = max(2, snapshot.cpu_count // 2) if profile == "cpu" else None

    return RuntimePlan(
        profile=profile,
        model=model,
        num_ctx=num_ctx,
        num_predict=num_predict,
        keep_alive=keep_alive,
        think=think,
        num_thread=num_thread,
        effective_free_vram_mb=effective_free_vram_mb,
        reason=reason,
    )
