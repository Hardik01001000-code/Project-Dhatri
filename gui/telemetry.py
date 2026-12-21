"""Lightweight hardware telemetry sampler for Dhatri CyberLife FUI.

Queries GPU name, VRAM utilization, GPU temperature, GPU compute load (via NVML
when available, falling back cleanly to PyTorch CUDA), and host RAM (via psutil
or Win32 GlobalMemoryStatusEx). Never raises on headless or CPU-only systems.
"""

from __future__ import annotations

import ctypes
import os
import threading
import time
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class SystemTelemetrySnapshot:
    """Point-in-time hardware metrics used across the FUI gauges and diagnostics."""

    gpu_name: str
    cuda_available: bool
    vram_used_gb: float
    vram_total_gb: float
    vram_percent: float
    gpu_temp_c: Optional[int]
    gpu_load_percent: float
    ram_used_gb: float
    ram_total_gb: float
    ram_percent: float


_NVML_READY: Optional[bool] = None
_NVML_HANDLE = None


def _ensure_nvml():
    global _NVML_READY, _NVML_HANDLE
    if _NVML_READY is False:
        return None
    if _NVML_READY is True and _NVML_HANDLE is not None:
        return _NVML_HANDLE
    try:
        import pynvml

        pynvml.nvmlInit()
        _NVML_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)
        _NVML_READY = True
        return _NVML_HANDLE
    except Exception:
        _NVML_READY = False
        _NVML_HANDLE = None
        return None


def _query_ram_gb() -> tuple[float, float, float]:
    try:
        import psutil

        vm = psutil.virtual_memory()
        gb = 1024.0 ** 3
        used = vm.used / gb
        total = vm.total / gb
        return round(used, 1), round(total, 1), round(float(vm.percent), 1)
    except Exception:
        pass

    if os.name == "nt":
        try:
            class _MemoryStatusEx(ctypes.Structure):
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

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                gb = 1024.0 ** 3
                total = stat.ullTotalPhys / gb
                used = (stat.ullTotalPhys - stat.ullAvailPhys) / gb
                return round(used, 1), round(total, 1), float(stat.dwMemoryLoad)
        except Exception:
            pass

    return 0.0, 0.0, 0.0


def _short_gpu_name(raw_name: str) -> str:
    name = (raw_name or "CPU MODE").strip()
    for prefix in ("NVIDIA GeForce ", "NVIDIA "):
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    if "Laptop GPU" in name:
        name = name.replace(" Laptop GPU", "")
    return name.strip() or "GPU"


def collect_hardware_telemetry() -> SystemTelemetrySnapshot:
    """Gather current GPU, VRAM, thermal, and system RAM telemetry safely."""
    ram_used_gb, ram_total_gb, ram_percent = _query_ram_gb()

    gpu_name = "CPU FALLBACK"
    cuda_available = False
    vram_used_gb = 0.0
    vram_total_gb = 0.0
    vram_percent = 0.0
    gpu_temp_c: Optional[int] = None
    gpu_load_percent = 0.0

    handle = _ensure_nvml()
    if handle is not None:
        try:
            import pynvml

            raw_name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(raw_name, bytes):
                raw_name = raw_name.decode("utf-8", errors="ignore")
            gpu_name = _short_gpu_name(str(raw_name))
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            gb = 1024.0 ** 3
            vram_total_gb = round(mem.total / gb, 1)
            vram_used_gb = round(mem.used / gb, 1)
            vram_percent = round((mem.used / mem.total) * 100.0, 1) if mem.total else 0.0
            try:
                gpu_temp_c = int(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
            except Exception:
                gpu_temp_c = None
            try:
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                gpu_load_percent = float(util.gpu)
            except Exception:
                gpu_load_percent = 0.0
            cuda_available = True
        except Exception:
            pass

    if not cuda_available:
        try:
            import torch

            if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                cuda_available = True
                gpu_name = _short_gpu_name(torch.cuda.get_device_name(0))
                free_b, total_b = torch.cuda.mem_get_info(0)
                gb = 1024.0 ** 3
                vram_total_gb = round(total_b / gb, 1)
                vram_used_gb = round(max(0, total_b - free_b) / gb, 1)
                vram_percent = round((vram_used_gb / vram_total_gb) * 100.0, 1) if vram_total_gb else 0.0
        except Exception:
            pass

    return SystemTelemetrySnapshot(
        gpu_name=gpu_name,
        cuda_available=cuda_available,
        vram_used_gb=vram_used_gb,
        vram_total_gb=vram_total_gb,
        vram_percent=vram_percent,
        gpu_temp_c=gpu_temp_c,
        gpu_load_percent=gpu_load_percent,
        ram_used_gb=ram_used_gb,
        ram_total_gb=ram_total_gb,
        ram_percent=ram_percent,
    )


_CACHE_LOCK = threading.Lock()
_CACHED_SNAPSHOT: SystemTelemetrySnapshot = SystemTelemetrySnapshot(
    gpu_name="PROBING...",
    cuda_available=False,
    vram_used_gb=0.0,
    vram_total_gb=0.0,
    vram_percent=0.0,
    gpu_temp_c=None,
    gpu_load_percent=0.0,
    ram_used_gb=0.0,
    ram_total_gb=0.0,
    ram_percent=0.0,
)
_LAST_SAMPLE_TS: float = 0.0
_REFRESHING: bool = False


def _refresh_cache_worker() -> None:
    global _CACHED_SNAPSHOT, _LAST_SAMPLE_TS, _REFRESHING
    try:
        snap = collect_hardware_telemetry()
        with _CACHE_LOCK:
            _CACHED_SNAPSHOT = snap
            _LAST_SAMPLE_TS = time.monotonic()
    finally:
        with _CACHE_LOCK:
            _REFRESHING = False


def get_cached_hardware_telemetry(max_age_sec: float = 2.0) -> SystemTelemetrySnapshot:
    """Return latest hardware telemetry immediately without blocking the UI thread.

    Spawns a single background daemon thread when cached data is stale so cold
    NVML / PyTorch initialization (1.3s+) never stalls Qt painting or input.
    """
    global _REFRESHING
    now = time.monotonic()
    with _CACHE_LOCK:
        snap = _CACHED_SNAPSHOT
        stale = (_LAST_SAMPLE_TS == 0.0) or ((now - _LAST_SAMPLE_TS) >= max_age_sec)
        should_spawn = stale and not _REFRESHING
        if should_spawn:
            _REFRESHING = True
    if should_spawn:
        threading.Thread(
            target=_refresh_cache_worker,
            daemon=True,
            name="dhatri-hw-telemetry",
        ).start()
    return snap
