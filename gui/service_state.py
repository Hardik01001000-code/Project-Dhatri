"""Unified microservice readiness state machine for Project Dhatri GUI.

Centralizes status semantics, accent colors, badge labels, and online checks
for Brain, Listen, Speak, and Vision so every view stays synchronized.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict

from PyQt6.QtCore import QObject, pyqtSignal


class ServiceStatus(str, Enum):
    """Canonical lifecycle states surfaced in the desktop UI."""

    OFFLINE = "offline"
    LOADING = "loading"
    ONLINE = "online"
    MUTED = "muted"
    MUTED_LAZY = "muted_lazy"
    DEGRADED = "degraded"
    ERROR = "error"


SERVICE_IDS: tuple[str, ...] = ("brain", "listen", "speak", "vision")


@dataclass(frozen=True)
class ServiceStateInfo:
    """Snapshot of a single microservice's current UI readiness state."""

    service_id: str
    status: ServiceStatus
    detail: str = ""


# Palette tokens kept in sync with gui.styles (duplicated here only as plain hex
# strings to avoid circular imports during early module load).
_STATUS_COLOR: Dict[ServiceStatus, str] = {
    ServiceStatus.ONLINE: "#38BDF8",      # Ice-cyan
    ServiceStatus.LOADING: "#F59E0B",     # Amber pulse
    ServiceStatus.DEGRADED: "#F59E0B",    # Amber warning
    ServiceStatus.ERROR: "#F87171",       # Coral fault
    ServiceStatus.MUTED: "#64748B",       # Desaturated slate
    ServiceStatus.MUTED_LAZY: "#526072",  # Dim slate (deferred load)
    ServiceStatus.OFFLINE: "#526072",     # Dim slate (stopped)
}

_STATUS_BADGE: Dict[ServiceStatus, str] = {
    ServiceStatus.ONLINE: "ONLINE",
    ServiceStatus.LOADING: "INIT",
    ServiceStatus.DEGRADED: "DEGRADED",
    ServiceStatus.ERROR: "FAULT",
    ServiceStatus.MUTED: "MUTED",
    ServiceStatus.MUTED_LAZY: "LAZY",
    ServiceStatus.OFFLINE: "OFFLINE",
}

_STATUS_PROP: Dict[ServiceStatus, str] = {
    ServiceStatus.ONLINE: "online",
    ServiceStatus.LOADING: "loading",
    ServiceStatus.DEGRADED: "degraded",
    ServiceStatus.ERROR: "error",
    ServiceStatus.MUTED: "muted",
    ServiceStatus.MUTED_LAZY: "muted",
    ServiceStatus.OFFLINE: "offline",
}


def coerce_service_status(raw: ServiceStatus | str) -> ServiceStatus:
    """Normalize arbitrary status strings into a valid ServiceStatus."""
    if isinstance(raw, ServiceStatus):
        return raw
    norm = str(raw or "").strip().lower()
    mapping = {
        "online": ServiceStatus.ONLINE,
        "ready": ServiceStatus.ONLINE,
        "active": ServiceStatus.ONLINE,
        "armed": ServiceStatus.ONLINE,
        "wakeword": ServiceStatus.ONLINE,
        "recording": ServiceStatus.ONLINE,
        "follow_up": ServiceStatus.ONLINE,
        "processing": ServiceStatus.ONLINE,
        "speaking": ServiceStatus.ONLINE,
        "loading": ServiceStatus.LOADING,
        "starting": ServiceStatus.LOADING,
        "init": ServiceStatus.LOADING,
        "initializing": ServiceStatus.LOADING,
        "stt_loading": ServiceStatus.LOADING,
        "recovering": ServiceStatus.LOADING,
        "degraded": ServiceStatus.DEGRADED,
        "standby": ServiceStatus.OFFLINE,
        "stopped": ServiceStatus.OFFLINE,
        "offline": ServiceStatus.OFFLINE,
        "muted": ServiceStatus.MUTED,
        "muted_lazy": ServiceStatus.MUTED_LAZY,
        "lazy": ServiceStatus.MUTED_LAZY,
        "error": ServiceStatus.ERROR,
        "fault": ServiceStatus.ERROR,
        "mic_error": ServiceStatus.ERROR,
        "camera_error": ServiceStatus.ERROR,
        "model_error": ServiceStatus.ERROR,
    }
    return mapping.get(norm, ServiceStatus.OFFLINE)


def service_accent_color(status: ServiceStatus | str, *, online_color: str = "#38BDF8") -> str:
    """Return the hex accent color representing a service lifecycle state."""
    st = coerce_service_status(status)
    if st is ServiceStatus.ONLINE:
        return online_color
    return _STATUS_COLOR[st]


def service_badge_text(status: ServiceStatus | str) -> str:
    """Return short uppercase status badge copy for HUD rows and cards."""
    return _STATUS_BADGE[coerce_service_status(status)]


def service_qss_property(status: ServiceStatus | str) -> str:
    """Return the QSS dynamic property value for ``serviceState`` selectors."""
    return _STATUS_PROP[coerce_service_status(status)]


def service_is_online(status: ServiceStatus | str) -> bool:
    """Return True strictly when the service is fully online and ready."""
    return coerce_service_status(status) is ServiceStatus.ONLINE


def service_is_dimmed(status: ServiceStatus | str) -> bool:
    """Return True when the service should visually appear greyed out."""
    return coerce_service_status(status) in (
        ServiceStatus.OFFLINE,
        ServiceStatus.LOADING,
        ServiceStatus.MUTED,
        ServiceStatus.MUTED_LAZY,
    )


def apply_service_state_property(widget, status: ServiceStatus | str) -> None:
    """Apply ``serviceState`` dynamic property and refresh widget polish if changed."""
    if widget is None:
        return
    prop_val = service_qss_property(status)
    if widget.property("serviceState") != prop_val:
        widget.setProperty("serviceState", prop_val)
        style = widget.style()
        if style is not None:
            style.unpolish(widget)
            style.polish(widget)
        widget.update()


class ServiceStateStore(QObject):
    """Observable store tracking live readiness of all 4 Dhatri microservices."""

    state_changed = pyqtSignal(str, str, str)  # (service_id, status_value, detail)
    summary_changed = pyqtSignal(int, int)     # (online_count, total_count)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._states: Dict[str, ServiceStateInfo] = {
            "brain": ServiceStateInfo("brain", ServiceStatus.LOADING, "Initializing cognitive engine..."),
            "listen": ServiceStateInfo("listen", ServiceStatus.LOADING, "Starting microphone & wake word..."),
            "speak": ServiceStateInfo("speak", ServiceStatus.LOADING, "Preparing voice synthesis..."),
            "vision": ServiceStateInfo("vision", ServiceStatus.OFFLINE, "Optic pipeline stopped."),
        }

    def get(self, service_id: str) -> ServiceStateInfo:
        return self._states.get(
            service_id,
            ServiceStateInfo(service_id, ServiceStatus.OFFLINE, ""),
        )

    def status(self, service_id: str) -> ServiceStatus:
        return self.get(service_id).status

    def detail(self, service_id: str) -> str:
        return self.get(service_id).detail

    def set_state(self, service_id: str, status: ServiceStatus | str, detail: str = "") -> bool:
        """Update service state; emit signals only when status or detail changes."""
        if service_id not in self._states:
            return False
        new_status = coerce_service_status(status)
        new_detail = str(detail or "").strip()
        prev = self._states[service_id]
        if prev.status is new_status and prev.detail == new_detail:
            return False
        self._states[service_id] = ServiceStateInfo(service_id, new_status, new_detail)
        self.state_changed.emit(service_id, new_status.value, new_detail)
        online_cnt, total_cnt = self.online_counts()
        self.summary_changed.emit(online_cnt, total_cnt)
        return True

    def snapshot(self) -> Dict[str, ServiceStateInfo]:
        return dict(self._states)

    def online_counts(self) -> tuple[int, int]:
        online = sum(1 for info in self._states.values() if info.status is ServiceStatus.ONLINE)
        return online, len(self._states)
