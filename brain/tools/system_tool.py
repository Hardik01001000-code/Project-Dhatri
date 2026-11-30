"""Local System & Microservice Status Tool for Dhatri Brain."""

from __future__ import annotations

import sys

from brain.resource_manager import get_hardware_snapshot

SYSTEM_STATUS_TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "get_system_status",
        "description": (
            "Inspect real-time local hardware resources (CPU, RAM, GPU VRAM) and the active "
            "status of Dhatri's Vision, Voice, and Memory subsystems. Call this when the user "
            "asks about system diagnostics, hardware load, VRAM, or active modules."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
}


def get_system_status() -> str:
    """Return a concise, grounded snapshot of hardware and microservice state."""
    snap = get_hardware_snapshot()
    parts = [f"CPU cores: {snap.cpu_count}"]
    if snap.ram_total_mb is not None and snap.ram_free_mb is not None:
        used_ram = snap.ram_total_mb - snap.ram_free_mb
        parts.append(
            f"RAM: {used_ram / 1024.0:.1f} GB / {snap.ram_total_mb / 1024.0:.1f} GB used "
            f"({snap.ram_free_mb / 1024.0:.1f} GB free)"
        )
    if snap.cuda_available and snap.vram_total_mb is not None and snap.vram_free_mb is not None:
        parts.append(
            f"GPU VRAM free: {snap.vram_free_mb:.0f} MB / {snap.vram_total_mb:.0f} MB"
        )
    else:
        parts.append("GPU CUDA: unavailable (CPU mode)")

    parts.append(f"Vision HUD: {'active' if snap.vision_active else 'off'}")
    parts.append(f"Voice TTS: {'muted' if snap.tts_muted else 'enabled'}")

    vms = sys.modules.get("vision_microservice.main_vision_service")
    if vms is not None:
        try:
            v_diag = vms.get_vision_diagnostics()
            if str(v_diag.get("status", "")).upper() == "ONLINE":
                parts.append(
                    f"Vision model: {v_diag.get('yolo_model')} ({v_diag.get('inference_ms', 0):.0f}ms)"
                )
        except Exception:
            pass

    return " | ".join(parts)
