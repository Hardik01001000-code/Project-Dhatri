"""Ultra-slim 44px transparent FUI Command Header with live service readiness pills."""

from __future__ import annotations

from typing import Dict

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy

from gui.service_state import (
    ServiceStatus,
    apply_service_state_property,
    coerce_service_status,
)
from gui.styles import (
    COLOR_ERROR,
    COLOR_OFFLINE,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_SUCCESS,
    COLOR_TEXT_MUTED,
    COLOR_TEXT_SECONDARY,
    FONT_MONO,
)


class HeaderBar(QFrame):
    """44px translucent FUI top bar with stable-width grey-out subsystem pills."""

    vision_toggled = pyqtSignal(bool)
    listen_toggled = pyqtSignal(bool)
    mute_toggled = pyqtSignal(bool)
    clear_chat_clicked = pyqtSignal()
    diagnostics_clicked = pyqtSignal()
    settings_clicked = pyqtSignal()
    core_clicked = pyqtSignal()
    faces_clicked = pyqtSignal()
    lock_clicked = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("headerBar")
        self.setFixedHeight(44)
        self._active_page = "core"
        self._offline_mode = False
        self._echo_gated = False
        self._pulse_on = True
        self._service_states: Dict[str, tuple[ServiceStatus, str]] = {
            "brain": (ServiceStatus.LOADING, "Initializing cognitive engine..."),
            "listen": (ServiceStatus.LOADING, "Initializing microphone & wake word..."),
            "speak": (ServiceStatus.LOADING, "Preparing voice synthesis..."),
            "vision": (ServiceStatus.OFFLINE, "Optic pipeline stopped."),
        }

        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 0, 14, 0)
        layout.setSpacing(8)

        # Left: Indicator + Wordmark + Context Tag + Fixed-Height Status Pill
        left_box = QHBoxLayout()
        left_box.setSpacing(8)
        left_box.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        self.ring_dot = QLabel("○")
        self.ring_dot.setFixedWidth(14)
        self.ring_dot.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.ring_dot.setStyleSheet(
            f"color: {COLOR_SECONDARY}; font-size: 13px; font-weight: 800;"
        )
        left_box.addWidget(self.ring_dot, alignment=Qt.AlignmentFlag.AlignVCenter)

        self.title_label = QLabel("DHATRI")
        self.title_label.setObjectName("brandTitle")
        left_box.addWidget(self.title_label, alignment=Qt.AlignmentFlag.AlignVCenter)

        self.page_tag_lbl = QLabel("")
        self.page_tag_lbl.setObjectName("brandSubtitle")
        self.page_tag_lbl.hide()
        left_box.addWidget(self.page_tag_lbl, alignment=Qt.AlignmentFlag.AlignVCenter)

        self.status_pill = QLabel("● INIT")
        self.status_pill.setFixedHeight(22)
        self.status_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_pill.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        left_box.addWidget(self.status_pill, alignment=Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(left_box)

        layout.addStretch(1)

        # Center: Compact Environment Telemetry Line (shrinks cleanly on narrow windows)
        self.center_dot = QLabel("●")
        self.center_dot.setStyleSheet(f"color: {COLOR_PRIMARY}; font-size: 8px;")
        layout.addWidget(self.center_dot, alignment=Qt.AlignmentFlag.AlignVCenter)

        self.center_status_lbl = QLabel("LOCAL // HYBRID")
        self.center_status_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.2px; color: {COLOR_PRIMARY};"
        )
        self.center_status_lbl.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        layout.addWidget(self.center_status_lbl, alignment=Qt.AlignmentFlag.AlignVCenter)

        layout.addStretch(1)

        # Right: Stable-width Subsystem & Navigation Pills
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(5)
        btn_layout.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        self.vision_btn = QPushButton("◌ VISION")
        self.vision_btn.setObjectName("visionToggleBtn")
        self.vision_btn.setCheckable(True)
        self.vision_btn.setFixedWidth(78)
        self.vision_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.vision_btn.setToolTip("Vision offline — click to start (Ctrl+Shift+V)")
        self.vision_btn.toggled.connect(self._on_vision_toggled)
        btn_layout.addWidget(self.vision_btn)

        self.listen_btn = QPushButton("◌ MIC")
        self.listen_btn.setObjectName("listenToggleBtn")
        self.listen_btn.setCheckable(True)
        self.listen_btn.setChecked(True)
        self.listen_btn.setFixedWidth(66)
        self.listen_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.listen_btn.setToolTip("Initializing microphone & wake word... (Ctrl+Space)")
        self.listen_btn.toggled.connect(self._on_listen_toggled)
        btn_layout.addWidget(self.listen_btn)

        self.mute_btn = QPushButton("◌ VOICE")
        self.mute_btn.setObjectName("muteToggleBtn")
        self.mute_btn.setCheckable(True)
        self.mute_btn.setFixedWidth(72)
        self.mute_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.mute_btn.setToolTip("Preparing voice synthesis... (Ctrl+M)")
        self.mute_btn.toggled.connect(self._on_mute_toggled)
        btn_layout.addWidget(self.mute_btn)

        self.clear_btn = QPushButton("CLEAR")
        self.clear_btn.setObjectName("navPill")
        self.clear_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.clear_btn.setToolTip("Clear Conversation Window (Ctrl+L)")
        self.clear_btn.clicked.connect(self.clear_chat_clicked.emit)
        btn_layout.addWidget(self.clear_btn)

        self.diag_btn = QPushButton("DIAG")
        self.diag_btn.setObjectName("navPill")
        self.diag_btn.setCheckable(True)
        self.diag_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.diag_btn.setToolTip("Biocomponent Diagnostics & Edge Mesh (F1 / Ctrl+I)")
        self.diag_btn.clicked.connect(self.diagnostics_clicked.emit)
        btn_layout.addWidget(self.diag_btn)

        self.settings_btn = QPushButton("SETTINGS")
        self.settings_btn.setObjectName("navPill")
        self.settings_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.settings_btn.setToolTip("Configure Audio, Voice, Vision & Brain (Ctrl+,)")
        self.settings_btn.clicked.connect(self.settings_clicked.emit)
        btn_layout.addWidget(self.settings_btn)

        self.lock_btn = QPushButton("LOCKED")
        self.lock_btn.setObjectName("navPill")
        self.lock_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.lock_btn.setToolTip("Master Identity Lock / Owner Password Unlock")
        self.lock_btn.clicked.connect(self.lock_clicked.emit)
        btn_layout.addWidget(self.lock_btn)

        self.core_btn = QPushButton("CORE")
        self.core_btn.setObjectName("navPill")
        self.core_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.core_btn.setToolTip("Return to Dhatri Core Interface (Esc)")
        self.core_btn.clicked.connect(self.core_clicked.emit)
        self.core_btn.hide()
        btn_layout.addWidget(self.core_btn)

        layout.addLayout(btn_layout)

        # Single lightweight shared timer to pulse dot on LOADING pills
        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(480)
        self._pulse_timer.timeout.connect(self._on_pulse_tick)

        self._apply_pill("● INIT", COLOR_SECONDARY, "rgba(245, 158, 11, 0.12)")
        self._refresh_service_pills()

    def hideEvent(self, event) -> None:
        self._pulse_timer.stop()
        super().hideEvent(event)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._sync_pulse_timer()

    def _sync_pulse_timer(self) -> None:
        has_loading = any(st is ServiceStatus.LOADING for st, _ in self._service_states.values())
        if has_loading and self.isVisible():
            if not self._pulse_timer.isActive():
                self._pulse_timer.start()
        else:
            self._pulse_timer.stop()
            self._pulse_on = True

    def _on_pulse_tick(self) -> None:
        self._pulse_on = not self._pulse_on
        self._refresh_service_pills()

    def set_service_state(self, service_id: str, status: ServiceStatus | str, detail: str = "") -> None:
        """Apply live grey-out / loading / online visuals for any subsystem."""
        st = coerce_service_status(status)
        if service_id not in self._service_states:
            return
        self._service_states[service_id] = (st, detail)
        self._sync_pulse_timer()
        self._refresh_service_pills()

    def _glyph_for(self, status: ServiceStatus) -> str:
        if status is ServiceStatus.ONLINE:
            return "●"
        if status is ServiceStatus.LOADING:
            return "◐" if self._pulse_on else "◑"
        if status is ServiceStatus.ERROR:
            return "!"
        if status is ServiceStatus.DEGRADED:
            return "△"
        return "◌"

    def _refresh_service_pills(self) -> None:
        # Vision pill
        v_st, v_det = self._service_states["vision"]
        self.vision_btn.setText(f"{self._glyph_for(v_st)} VISION")
        apply_service_state_property(self.vision_btn, v_st)
        v_tip = {
            ServiceStatus.ONLINE: "Optic feed live — click to stop (Ctrl+Shift+V)",
            ServiceStatus.LOADING: f"Vision initializing: {v_det or 'Loading camera & models...'} (click to cancel)",
            ServiceStatus.ERROR: f"Vision fault: {v_det or 'Camera/model error'} — click to retry",
        }.get(v_st, "Vision offline — click to start (Ctrl+Shift+V)")
        self.vision_btn.setToolTip(v_tip)

        # Listen pill
        l_st, l_det = self._service_states["listen"]
        if not self.listen_btn.isChecked():
            l_vis = ServiceStatus.OFFLINE
            l_text = "◌ MIC"
            l_tip = "Microphone paused — click to enable (Ctrl+Space)"
        elif self._echo_gated and l_st is ServiceStatus.ONLINE:
            l_vis = ServiceStatus.DEGRADED
            l_text = "◎ MIC"
            l_tip = "Microphone echo-gated while Dhatri speaks (Ctrl+Space to pause)"
        else:
            l_vis = l_st
            l_text = f"{self._glyph_for(l_st)} MIC"
            l_tip = {
                ServiceStatus.ONLINE: "Microphone armed for wake word 'Dhatri' (Ctrl+Space)",
                ServiceStatus.LOADING: f"Audio initializing: {l_det or 'Loading mic/STT...'} (click to pause)",
                ServiceStatus.ERROR: f"Microphone fault: {l_det or 'Error'} — toggle OFF/ON to retry",
            }.get(l_st, "Microphone offline — click to enable (Ctrl+Space)")
        self.listen_btn.setText(l_text)
        apply_service_state_property(self.listen_btn, l_vis)
        self.listen_btn.setToolTip(l_tip)

        # Speak pill
        s_st, s_det = self._service_states["speak"]
        if self.mute_btn.isChecked():
            s_vis = ServiceStatus.MUTED if s_st in (ServiceStatus.ONLINE, ServiceStatus.MUTED) else s_st
            s_text = "◌ MUTED"
            s_tip = (
                "Voice muted (TTS load deferred to save VRAM) — click to unmute & load (Ctrl+M)"
                if s_st is ServiceStatus.MUTED_LAZY
                else "Voice synthesis muted — click to unmute (Ctrl+M)"
            )
        else:
            s_vis = s_st
            s_text = f"{self._glyph_for(s_st)} VOICE"
            s_tip = {
                ServiceStatus.ONLINE: "MeloTTS + OpenVoice V2 ready — click to mute (Ctrl+M)",
                ServiceStatus.LOADING: f"Voice loading: {s_det or 'Initializing TTS models...'} (click to mute)",
                ServiceStatus.ERROR: f"Voice synthesis error: {s_det or 'Failed to load TTS'}",
            }.get(s_st, "Voice synthesis standing by (Ctrl+M)")
        self.mute_btn.setText(s_text)
        apply_service_state_property(self.mute_btn, s_vis)
        self.mute_btn.setToolTip(s_tip)

    def set_page_context(self, page: str, multimodal_active: bool = False) -> None:
        """Update header context tags and active pill state across Core/Diagnostics/Faces."""
        self._active_page = page
        if page == "diagnostics":
            self.page_tag_lbl.setText("// SCAN")
            self.page_tag_lbl.show()
            self.diag_btn.setChecked(True)
            self.core_btn.show()
            self.center_status_lbl.setText("EDGE MESH // DIAGNOSTICS")
            self.center_status_lbl.setStyleSheet(
                f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.2px; color: {COLOR_TEXT_SECONDARY};"
            )
        elif page == "faces":
            self.page_tag_lbl.setText("// FACES")
            self.page_tag_lbl.show()
            self.diag_btn.setChecked(False)
            self.core_btn.show()
            self.center_status_lbl.setText("SCRFD + ARCFACE // LOCAL")
            self.center_status_lbl.setStyleSheet(
                f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.2px; color: {COLOR_PRIMARY};"
            )
        else:
            self.diag_btn.setChecked(False)
            self.core_btn.hide()
            if multimodal_active:
                self.page_tag_lbl.setText("// HUD")
                self.page_tag_lbl.show()
                mode_str = "OPTICS + VOICE" if self.vision_btn.isChecked() else "DIALOGUE ACTIVE"
                self.center_status_lbl.setText(f"LOCAL // {mode_str}")
            else:
                self.page_tag_lbl.hide()
                seal = "AIR-GAP SEALED" if self._offline_mode else "HYBRID GROUNDING"
                self.center_status_lbl.setText(f"LOCAL // {seal}")
            self.center_status_lbl.setStyleSheet(
                f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.2px; color: {COLOR_PRIMARY};"
            )

    def set_offline_mode(self, offline: bool) -> None:
        self._offline_mode = bool(offline)
        if self._active_page == "core":
            self.set_page_context("core", multimodal_active=bool(self.page_tag_lbl.isVisible()))

    def set_echo_gated(self, gated: bool) -> None:
        self._echo_gated = bool(gated)
        self._refresh_service_pills()

    def _on_vision_toggled(self, checked: bool) -> None:
        self.vision_toggled.emit(checked)

    def set_vision_checked(self, checked: bool) -> None:
        self.vision_btn.blockSignals(True)
        self.vision_btn.setChecked(checked)
        self.vision_btn.blockSignals(False)
        self._refresh_service_pills()

    def _on_listen_toggled(self, checked: bool) -> None:
        self._refresh_service_pills()
        self.listen_toggled.emit(checked)

    def _on_mute_toggled(self, checked: bool) -> None:
        self._refresh_service_pills()
        self.mute_toggled.emit(checked)

    def set_mute_checked(self, checked: bool) -> None:
        self.mute_btn.blockSignals(True)
        self.mute_btn.setChecked(checked)
        self.mute_btn.blockSignals(False)
        self._refresh_service_pills()

    def update_state(self, state: str) -> None:
        state = (state or "STANDBY").upper()
        if state == "RECORDING":
            self._apply_pill("● CAPTURING", COLOR_SECONDARY, "rgba(245, 158, 11, 0.14)")
        elif state == "STT_LOADING":
            self._apply_pill("◐ STT INIT", COLOR_SECONDARY, "rgba(245, 158, 11, 0.12)")
        elif state == "PROCESSING":
            self._apply_pill("● COMPUTING", COLOR_PRIMARY, "rgba(56, 189, 248, 0.14)")
        elif state == "SPEAKING":
            self._apply_pill("● SPEAKING", COLOR_SUCCESS, "rgba(52, 211, 153, 0.14)")
        elif state == "FOLLOW_UP":
            self._apply_pill("◎ FOLLOW-UP", COLOR_SUCCESS, "rgba(52, 211, 153, 0.12)")
        elif state == "WAKEWORD":
            self._apply_pill("● ARMED", COLOR_PRIMARY, "rgba(56, 189, 248, 0.10)")
        elif state in ("LOADING", "STARTING", "INIT"):
            self._apply_pill("◐ INIT", COLOR_SECONDARY, "rgba(245, 158, 11, 0.12)")
        elif state == "RECOVERING":
            self._apply_pill("◐ RECOVER", COLOR_SECONDARY, "rgba(245, 158, 11, 0.14)")
        elif state in ("MIC_ERROR", "ERROR"):
            self._apply_pill("! FAULT", COLOR_ERROR, "rgba(248, 113, 113, 0.14)")
        else:
            self._apply_pill("◌ STANDBY", COLOR_OFFLINE, "rgba(148, 163, 184, 0.06)")

    def _apply_pill(self, text: str, color: str, bg: str) -> None:
        self.status_pill.setText(text)
        self.status_pill.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 0.9px; "
            f"color: {color}; padding: 0px 9px; border: 1px solid {color}; "
            f"background: {bg}; border-radius: 11px; font-weight: 600;"
        )
        self.ring_dot.setStyleSheet(f"color: {color}; font-size: 13px; font-weight: 800;")

    def update_identity_status(self, status: dict) -> None:
        """Render Master / Room Override / Locked state on the slim header pill."""
        if not status:
            return
        state = str(status.get("presence_state") or "")
        authorized = bool(status.get("is_master_authorized", False))
        override = bool(status.get("room_override_active", False))
        label = str(status.get("active_label") or ("MASTER" if authorized else "LOCKED"))
        queued = int(status.get("queued_reminders_count", 0) or 0)

        if override and authorized:
            text = "OVERRIDE"
            color = COLOR_SECONDARY
            bg = "rgba(245, 158, 11, 0.14)"
        elif authorized:
            text = "MASTER"
            color = COLOR_SUCCESS
            bg = "rgba(52, 211, 153, 0.12)"
        else:
            text = f"LOCKED ({queued})" if queued > 0 else "LOCKED"
            color = (
                COLOR_ERROR
                if state in ("spoof_or_ambiguous", "multi_person_detected")
                else COLOR_SECONDARY
            )
            bg = "rgba(248, 113, 113, 0.12)" if color == COLOR_ERROR else "rgba(245, 158, 11, 0.12)"

        self.lock_btn.setText(text)
        self.lock_btn.setToolTip(
            f"{label} — click to {'lock' if authorized and state != 'master_alone' else 'unlock with password'}"
        )
        self.lock_btn.setStyleSheet(
            f"QPushButton#navPill {{ font-family: {FONT_MONO}; font-size: 10px; font-weight: 700; "
            f"letter-spacing: 0.8px; color: {color}; background: {bg}; "
            f"border: 1px solid {color}; border-radius: 12px; padding: 0px 10px; "
            f"min-height: 24px; max-height: 24px; }}"
            f"QPushButton#navPill:hover {{ background: rgba(255, 255, 255, 0.10); }}"
        )

    def update_rms(self, rms: float) -> None:
        _ = rms
