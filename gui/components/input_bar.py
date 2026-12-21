"""Floating Smoked-Glass Capsule Command Dock with focus glow and zero scrollbar stub."""

from __future__ import annotations

from PyQt6.QtCore import QEvent, Qt, pyqtSignal
from PyQt6.QtGui import QCursor, QKeyEvent
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QPushButton, QTextEdit, QWidget

from gui.service_state import ServiceStatus, coerce_service_status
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


class AutoGrowTextEdit(QTextEdit):
    """Single-to-multi-line text input expanding smoothly up to 110px with no empty scrollbar."""

    send_requested = pyqtSignal(str)
    focus_changed = pyqtSignal(bool)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("chatInput")
        self.setPlaceholderText("Address Dhatri, or speak naturally...")
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setAcceptRichText(False)
        self.document().setDocumentMargin(2)
        self.setFixedHeight(34)
        self.textChanged.connect(self._adjust_height)

    def focusInEvent(self, event) -> None:
        super().focusInEvent(event)
        self.focus_changed.emit(True)

    def focusOutEvent(self, event) -> None:
        super().focusOutEvent(event)
        self.focus_changed.emit(False)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                super().keyPressEvent(event)
            else:
                text = self.toPlainText().strip()
                if text:
                    self.send_requested.emit(text)
                    self.clear()
                event.accept()
                return
        else:
            super().keyPressEvent(event)

    def _adjust_height(self) -> None:
        doc_height = int(self.document().size().height())
        desired = doc_height + 10
        new_height = max(34, min(110, desired))
        if self.height() != new_height:
            self.setFixedHeight(new_height)
        overflow = desired > 110
        policy = (
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
            if overflow
            else Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        if self.verticalScrollBarPolicy() != policy:
            self.setVerticalScrollBarPolicy(policy)


class InputBar(QWidget):
    """Floating capsule input dock with mic indicator, auto-send, interrupt, and send."""

    send_requested = pyqtSignal(str)
    auto_send_toggled = pyqtSignal(bool)
    interrupt_requested = pyqtSignal()
    mic_toggle_requested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._brain_status = ServiceStatus.LOADING
        self._listen_status = ServiceStatus.LOADING

        layout = QHBoxLayout(self)
        layout.setContentsMargins(18, 4, 18, 12)

        layout.addStretch(1)

        self.capsule = QFrame()
        self.capsule.setObjectName("inputCapsule")
        self.capsule.setMinimumWidth(440)
        self.capsule.setMaximumWidth(780)
        self.capsule.setProperty("focused", False)
        capsule_layout = QHBoxLayout(self.capsule)
        capsule_layout.setContentsMargins(8, 6, 8, 6)
        capsule_layout.setSpacing(8)

        # Leading mic indicator button
        self.mic_btn = QPushButton("◐")
        self.mic_btn.setFixedSize(36, 36)
        self.mic_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.mic_btn.setToolTip("Initializing microphone & wake word... (Ctrl+Space)")
        self.mic_btn.clicked.connect(self.mic_toggle_requested.emit)
        capsule_layout.addWidget(self.mic_btn)

        # Text input
        self.text_input = AutoGrowTextEdit()
        self.text_input.send_requested.connect(self._handle_send)
        self.text_input.focus_changed.connect(self._on_input_focus_changed)
        self.text_input.installEventFilter(self)
        capsule_layout.addWidget(self.text_input, stretch=1)

        # Auto-send voice toggle pill
        self.auto_send_btn = QPushButton("AUTO: ON")
        self.auto_send_btn.setCheckable(True)
        self.auto_send_btn.setChecked(True)
        self.auto_send_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.auto_send_btn.setToolTip(
            "Hands-free mode: automatically transmits transcribed speech"
        )
        self._apply_auto_send_style(True)
        self.auto_send_btn.toggled.connect(self._on_auto_send_toggle)
        capsule_layout.addWidget(self.auto_send_btn)

        # Contextual Interrupt pill
        self.interrupt_btn = QPushButton("INTERRUPT")
        self.interrupt_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.interrupt_btn.setToolTip("Immediately interrupt speech & generation (Esc)")
        self.interrupt_btn.setStyleSheet(
            f"QPushButton {{ border: 1px solid rgba(248, 113, 113, 0.45); "
            f"background: rgba(248, 113, 113, 0.12); color: {COLOR_ERROR}; "
            f"border-radius: 16px; padding: 6px 13px; font-family: {FONT_MONO}; "
            f"font-size: 10px; font-weight: 600; letter-spacing: 1px; }}"
            f"QPushButton:hover {{ background: rgba(248, 113, 113, 0.24); color: #ffffff; }}"
        )
        self.interrupt_btn.clicked.connect(self.interrupt_requested.emit)
        self.interrupt_btn.hide()
        capsule_layout.addWidget(self.interrupt_btn)

        # Primary Cyan SEND Button
        self.send_btn = QPushButton("SEND")
        self.send_btn.setObjectName("sendBtn")
        self.send_btn.setFixedHeight(34)
        self.send_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.send_btn.setToolTip("Transmit prompt (Enter)")
        self.send_btn.clicked.connect(self._on_send_clicked)
        capsule_layout.addWidget(self.send_btn)

        layout.addWidget(self.capsule, stretch=6)
        layout.addStretch(1)

        self.update_audio_state("LOADING")

    def eventFilter(self, obj, event) -> bool:
        if obj is self.text_input and event.type() in (QEvent.Type.FocusIn, QEvent.Type.FocusOut):
            self._on_input_focus_changed(event.type() == QEvent.Type.FocusIn)
        return super().eventFilter(obj, event)

    def _on_input_focus_changed(self, focused: bool) -> None:
        if self.capsule.property("focused") != focused:
            self.capsule.setProperty("focused", focused)
            style = self.capsule.style()
            if style is not None:
                style.unpolish(self.capsule)
                style.polish(self.capsule)
            self.capsule.update()

    def set_brain_service_status(self, status: ServiceStatus | str, detail: str = "") -> None:
        st = coerce_service_status(status)
        self._brain_status = st
        if st is ServiceStatus.ONLINE:
            self.text_input.setPlaceholderText("Address Dhatri, or speak naturally...")
            self.send_btn.setToolTip("Transmit prompt (Enter)")
        elif st is ServiceStatus.LOADING:
            self.text_input.setPlaceholderText("Brain warming up — messages will queue safely...")
            self.send_btn.setToolTip(f"Brain initializing: {detail or 'Starting local clerk...'}")
        elif st is ServiceStatus.DEGRADED:
            self.text_input.setPlaceholderText("Local Ollama offline — /ask or cloud fallback ready...")
            self.send_btn.setToolTip(detail or "Ollama unavailable — degraded mode")
        elif st is ServiceStatus.ERROR:
            self.text_input.setPlaceholderText("Brain fault — check Diagnostics (F1)")
            self.send_btn.setToolTip(detail or "Brain engine error")
        else:
            self.text_input.setPlaceholderText("Brain offline...")
            self.send_btn.setToolTip("Brain offline")

    def set_listen_service_status(self, status: ServiceStatus | str, detail: str = "") -> None:
        self._listen_status = coerce_service_status(status)
        if self._listen_status is ServiceStatus.LOADING:
            self.update_audio_state("LOADING")
            if detail:
                self.mic_btn.setToolTip(f"{detail} (Ctrl+Space)")
        elif self._listen_status is ServiceStatus.ERROR:
            self.update_audio_state("MIC_ERROR")
            if detail:
                self.mic_btn.setToolTip(f"Mic fault: {detail} — click to retry")
        elif self._listen_status is ServiceStatus.OFFLINE:
            self.update_audio_state("STANDBY")

    def _apply_auto_send_style(self, checked: bool) -> None:
        if checked:
            self.auto_send_btn.setText("AUTO: ON")
            self.auto_send_btn.setStyleSheet(
                f"QPushButton {{ background: rgba(52, 211, 153, 0.12); color: {COLOR_SUCCESS}; "
                f"border: 1px solid rgba(52, 211, 153, 0.4); border-radius: 14px; "
                f"padding: 5px 10px; font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 0.8px; }}"
                f"QPushButton:hover {{ background: rgba(52, 211, 153, 0.22); }}"
            )
        else:
            self.auto_send_btn.setText("AUTO: OFF")
            self.auto_send_btn.setStyleSheet(
                f"QPushButton {{ background: rgba(255, 255, 255, 0.04); color: {COLOR_TEXT_MUTED}; "
                f"border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 14px; "
                f"padding: 5px 10px; font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 0.8px; }}"
                f"QPushButton:hover {{ color: {COLOR_TEXT_SECONDARY}; }}"
            )

    def _on_auto_send_toggle(self, checked: bool) -> None:
        self._apply_auto_send_style(checked)
        self.auto_send_toggled.emit(checked)

    def is_auto_send_enabled(self) -> bool:
        return self.auto_send_btn.isChecked()

    def set_ai_busy(self, busy: bool) -> None:
        self.interrupt_btn.setVisible(bool(busy))

    def set_input_text(self, text: str) -> None:
        self.text_input.setPlainText(text)
        cursor = self.text_input.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        self.text_input.setTextCursor(cursor)
        self.text_input.setFocus()

    def _on_send_clicked(self) -> None:
        text = self.text_input.toPlainText().strip()
        if text:
            self._handle_send(text)
            self.text_input.clear()

    def _handle_send(self, text: str) -> None:
        self.send_requested.emit(text)

    def update_audio_state(self, state: str) -> None:
        """Update leading mic button glow based on listening state."""
        state = (state or "STANDBY").upper()
        if state == "RECORDING":
            self.mic_btn.setText("◉")
            self.mic_btn.setStyleSheet(
                f"QPushButton {{ border-radius: 18px; border: 1px solid {COLOR_SECONDARY}; "
                f"background: rgba(245, 158, 11, 0.20); color: {COLOR_SECONDARY}; font-size: 14px; padding: 0px; }}"
            )
            self.mic_btn.setToolTip("Capturing speech...")
        elif state == "FOLLOW_UP":
            self.mic_btn.setText("◎")
            self.mic_btn.setStyleSheet(
                f"QPushButton {{ border-radius: 18px; border: 1px solid {COLOR_SUCCESS}; "
                f"background: rgba(52, 211, 153, 0.14); color: {COLOR_SUCCESS}; font-size: 14px; padding: 0px; }}"
            )
            self.mic_btn.setToolTip("Listening for a follow-up (no wake word needed)...")
        elif state in ("STT_LOADING", "LOADING", "STARTING", "INIT"):
            self.mic_btn.setText("◐")
            self.mic_btn.setStyleSheet(
                f"QPushButton {{ border-radius: 18px; border: 1px dashed rgba(245, 158, 11, 0.55); "
                f"background: rgba(245, 158, 11, 0.08); color: {COLOR_SECONDARY}; font-size: 14px; padding: 0px; }}"
            )
            self.mic_btn.setToolTip(
                "Warming up speech recognition model..."
                if state == "STT_LOADING"
                else "Initializing microphone & wake word..."
            )
        elif state == "PROCESSING":
            self.mic_btn.setText("⚡")
            self.mic_btn.setStyleSheet(
                f"QPushButton {{ border-radius: 18px; border: 1px solid {COLOR_PRIMARY}; "
                f"background: rgba(56, 189, 248, 0.18); color: {COLOR_PRIMARY}; font-size: 14px; padding: 0px; }}"
            )
            self.mic_btn.setToolTip("Processing / Reasoning...")
        elif state == "SPEAKING":
            self.mic_btn.setText("🔊")
            self.mic_btn.setStyleSheet(
                f"QPushButton {{ border-radius: 18px; border: 1px solid {COLOR_SUCCESS}; "
                f"background: rgba(52, 211, 153, 0.18); color: {COLOR_SUCCESS}; font-size: 13px; padding: 0px; }}"
            )
            self.mic_btn.setToolTip("Dhatri speaking (Mic echo-gated)")
        elif state == "WAKEWORD":
            self.mic_btn.setText("🎙")
            self.mic_btn.setStyleSheet(
                f"QPushButton {{ border-radius: 18px; border: 1px solid rgba(56, 189, 248, 0.55); "
                f"background: rgba(56, 189, 248, 0.14); color: {COLOR_PRIMARY}; font-size: 14px; padding: 0px; }}"
            )
            self.mic_btn.setToolTip(
                "Armed — say 'Dhatri' or press Ctrl+Shift+Space to talk now"
            )
        elif state in ("MIC_ERROR", "RECOVERING"):
            self.mic_btn.setText("!")
            self.mic_btn.setStyleSheet(
                f"QPushButton {{ border-radius: 18px; border: 1px solid {COLOR_ERROR}; "
                f"background: rgba(248, 113, 113, 0.18); color: {COLOR_ERROR}; font-size: 14px; font-weight: 700; padding: 0px; }}"
            )
            self.mic_btn.setToolTip("Microphone issue — click to toggle/retry")
        else:
            self.mic_btn.setText("◌")
            self.mic_btn.setStyleSheet(
                f"QPushButton {{ border-radius: 18px; border: 1px solid rgba(148, 163, 184, 0.18); "
                f"background: rgba(14, 18, 26, 0.35); color: {COLOR_OFFLINE}; font-size: 14px; padding: 0px; }}"
            )
            self.mic_btn.setToolTip("Microphone offline / paused (Click or Ctrl+Space to enable)")
