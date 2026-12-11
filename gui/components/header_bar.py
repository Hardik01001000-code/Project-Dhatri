"""Ultra-slim 44px transparent FUI Command Header matching Stitch Screens 1–4."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton

from gui.styles import (
    COLOR_ERROR,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_SUCCESS,
    COLOR_TEXT_MUTED,
    COLOR_TEXT_SECONDARY,
    FONT_MONO,
)


class HeaderBar(QFrame):
    """44px translucent FUI top bar with subsystem pills and page navigation."""

    vision_toggled = pyqtSignal(bool)
    listen_toggled = pyqtSignal(bool)
    mute_toggled = pyqtSignal(bool)
    clear_chat_clicked = pyqtSignal()
    diagnostics_clicked = pyqtSignal()
    settings_clicked = pyqtSignal()
    core_clicked = pyqtSignal()
    faces_clicked = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("headerBar")
        self.setFixedHeight(44)
        self._active_page = "core"
        self._offline_mode = False
        self._echo_gated = False

        layout = QHBoxLayout(self)
        layout.setContentsMargins(18, 0, 18, 0)
        layout.setSpacing(12)

        # Left: Glowing Cyan Ring Indicator + DHATRI Wordmark + Context Tag
        left_box = QHBoxLayout()
        left_box.setSpacing(10)

        self.ring_dot = QLabel("○")
        self.ring_dot.setStyleSheet(
            f"color: {COLOR_PRIMARY}; font-size: 13px; font-weight: 800;"
        )
        left_box.addWidget(self.ring_dot)

        self.title_label = QLabel("DHATRI")
        self.title_label.setObjectName("brandTitle")
        left_box.addWidget(self.title_label)

        self.page_tag_lbl = QLabel("")
        self.page_tag_lbl.setObjectName("brandSubtitle")
        self.page_tag_lbl.hide()
        left_box.addWidget(self.page_tag_lbl)

        self.status_pill = QLabel("● ARMED")
        self.status_pill.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1px; "
            f"color: {COLOR_PRIMARY}; padding: 2px 8px; "
            f"border: 1px solid rgba(56, 189, 248, 0.30); "
            f"background: rgba(56, 189, 248, 0.10); border-radius: 10px;"
        )
        left_box.addWidget(self.status_pill)
        layout.addLayout(left_box)

        layout.addStretch(1)

        # Center: Air-gap / Environment Telemetry Line
        self.center_dot = QLabel("●")
        self.center_dot.setStyleSheet(f"color: {COLOR_PRIMARY}; font-size: 8px;")
        layout.addWidget(self.center_dot)

        self.center_status_lbl = QLabel("LOCAL EDGE // AIR-GAP ENFORCED")
        self.center_status_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.6px; "
            f"color: {COLOR_PRIMARY};"
        )
        layout.addWidget(self.center_status_lbl)

        layout.addStretch(1)

        # Right: Sleek Navigation & Subsystem Pills
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(6)

        self.vision_btn = QPushButton("VISION")
        self.vision_btn.setObjectName("visionToggleBtn")
        self.vision_btn.setCheckable(True)
        self.vision_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.vision_btn.setToolTip("Toggle Live Object Detection & Face Recognition (Ctrl+Shift+V)")
        self.vision_btn.toggled.connect(self._on_vision_toggled)
        btn_layout.addWidget(self.vision_btn)

        self.listen_btn = QPushButton("MIC")
        self.listen_btn.setObjectName("listenToggleBtn")
        self.listen_btn.setCheckable(True)
        self.listen_btn.setChecked(True)
        self.listen_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.listen_btn.setToolTip("Toggle Wake Word & Microphone Listening (Ctrl+Space)")
        self.listen_btn.toggled.connect(self._on_listen_toggled)
        btn_layout.addWidget(self.listen_btn)

        self.mute_btn = QPushButton("VOICE")
        self.mute_btn.setObjectName("muteToggleBtn")
        self.mute_btn.setCheckable(True)
        self.mute_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.mute_btn.setToolTip("Toggle TTS Voice Output / Mute (Ctrl+M)")
        self.mute_btn.toggled.connect(self._on_mute_toggled)
        btn_layout.addWidget(self.mute_btn)

        self.clear_btn = QPushButton("CLEAR")
        self.clear_btn.setObjectName("navPill")
        self.clear_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.clear_btn.setToolTip("Clear Conversation Window (Ctrl+L)")
        self.clear_btn.clicked.connect(self.clear_chat_clicked.emit)
        btn_layout.addWidget(self.clear_btn)

        self.diag_btn = QPushButton("DIAGNOSTICS")
        self.diag_btn.setObjectName("navPill")
        self.diag_btn.setCheckable(True)
        self.diag_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.diag_btn.setToolTip("Biocomponent Diagnostics & Edge Mesh (F1)")
        self.diag_btn.clicked.connect(self.diagnostics_clicked.emit)
        btn_layout.addWidget(self.diag_btn)

        self.settings_btn = QPushButton("SETTINGS")
        self.settings_btn.setObjectName("navPill")
        self.settings_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.settings_btn.setToolTip("Configure Audio, Voice, Vision & Brain (Ctrl+,)")
        self.settings_btn.clicked.connect(self.settings_clicked.emit)
        btn_layout.addWidget(self.settings_btn)

        self.core_btn = QPushButton("CORE")
        self.core_btn.setObjectName("navPill")
        self.core_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.core_btn.setToolTip("Return to Dhatri Core Interface (Esc)")
        self.core_btn.clicked.connect(self.core_clicked.emit)
        self.core_btn.hide()
        btn_layout.addWidget(self.core_btn)

        layout.addLayout(btn_layout)

    def set_page_context(self, page: str, multimodal_active: bool = False) -> None:
        """Update header context tags and active pill state across Core/Diagnostics/Faces."""
        self._active_page = page
        if page == "diagnostics":
            self.page_tag_lbl.setText("// BIOCOMPONENT_SCAN")
            self.page_tag_lbl.show()
            self.diag_btn.setChecked(True)
            self.core_btn.show()
            self.center_status_lbl.setText("EDGE MESH // BIOCOMPONENT DIAGNOSTICS")
            self.center_status_lbl.setStyleSheet(
                f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.5px; color: {COLOR_TEXT_SECONDARY};"
            )
        elif page == "faces":
            self.page_tag_lbl.setText("// BIOMETRIC_MATRIX")
            self.page_tag_lbl.show()
            self.diag_btn.setChecked(False)
            self.core_btn.show()
            self.center_status_lbl.setText("SCRFD-10GF + ARCFACE-R50 // SQLITE CACHE")
            self.center_status_lbl.setStyleSheet(
                f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.5px; color: {COLOR_PRIMARY};"
            )
        else:
            self.diag_btn.setChecked(False)
            self.core_btn.hide()
            if multimodal_active:
                self.page_tag_lbl.setText("// MULTIMODAL HUD")
                self.page_tag_lbl.show()
                mode_str = "OPTICS + VOICE ACTIVE" if self.vision_btn.isChecked() else "DIALOGUE STREAM ACTIVE"
                self.center_status_lbl.setText(f"LOCAL EDGE // {mode_str}")
            else:
                self.page_tag_lbl.hide()
                seal = "AIR-GAP ENFORCED" if self._offline_mode else "HYBRID GROUNDING"
                self.center_status_lbl.setText(f"LOCAL EDGE // {seal}")
            self.center_status_lbl.setStyleSheet(
                f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.5px; color: {COLOR_PRIMARY};"
            )

    def set_offline_mode(self, offline: bool) -> None:
        self._offline_mode = bool(offline)
        if self._active_page == "core":
            self.set_page_context("core", multimodal_active=bool(self.page_tag_lbl.isVisible()))

    def set_echo_gated(self, gated: bool) -> None:
        self._echo_gated = bool(gated)
        if self.listen_btn.isChecked():
            self.listen_btn.setText("MIC: GATED" if gated else "MIC")

    def _on_vision_toggled(self, checked: bool) -> None:
        self.vision_btn.setText("VISION: ON" if checked else "VISION")
        self.vision_toggled.emit(checked)

    def set_vision_checked(self, checked: bool) -> None:
        self.vision_btn.blockSignals(True)
        self.vision_btn.setChecked(checked)
        self.vision_btn.setText("VISION: ON" if checked else "VISION")
        self.vision_btn.blockSignals(False)

    def _on_listen_toggled(self, checked: bool) -> None:
        if checked:
            self.listen_btn.setText("MIC: GATED" if self._echo_gated else "MIC")
        else:
            self.listen_btn.setText("MIC: OFF")
        self.listen_toggled.emit(checked)

    def _on_mute_toggled(self, checked: bool) -> None:
        self.mute_btn.setText("MUTED" if checked else "VOICE")
        self.mute_toggled.emit(checked)

    def set_mute_checked(self, checked: bool) -> None:
        self.mute_btn.blockSignals(True)
        self.mute_btn.setChecked(checked)
        self.mute_btn.setText("MUTED" if checked else "VOICE")
        self.mute_btn.blockSignals(False)

    def update_state(self, state: str) -> None:
        state = (state or "STANDBY").upper()
        if state == "RECORDING":
            self._apply_pill("● CAPTURING", COLOR_SECONDARY, "rgba(245, 158, 11, 0.14)")
        elif state == "PROCESSING":
            self._apply_pill("● COMPUTING", COLOR_PRIMARY, "rgba(56, 189, 248, 0.14)")
        elif state == "SPEAKING":
            self._apply_pill("● SPEAKING", COLOR_SUCCESS, "rgba(52, 211, 153, 0.14)")
        elif state == "WAKEWORD":
            self._apply_pill("● ARMED", COLOR_PRIMARY, "rgba(56, 189, 248, 0.10)")
        elif state == "RECOVERING":
            self._apply_pill("● RECOVERING", COLOR_SECONDARY, "rgba(245, 158, 11, 0.14)")
        elif state == "MIC_ERROR":
            self._apply_pill("● MIC FAULT", COLOR_ERROR, "rgba(248, 113, 113, 0.14)")
        else:
            self._apply_pill("● STANDBY", COLOR_TEXT_MUTED, "rgba(255, 255, 255, 0.04)")

    def _apply_pill(self, text: str, color: str, bg: str) -> None:
        self.status_pill.setText(text)
        self.status_pill.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1px; "
            f"color: {color}; padding: 2px 9px; border: 1px solid {color}; "
            f"background: {bg}; border-radius: 10px; font-weight: 600;"
        )
        self.ring_dot.setStyleSheet(f"color: {color}; font-size: 13px; font-weight: 800;")

    def update_rms(self, rms: float) -> None:
        # Kept for MainWindow API compatibility; rms drives Center Core waveform directly.
        _ = rms
