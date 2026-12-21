"""Standalone Detachable CyberLife FUI Vision Window."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QCursor, QImage, QPixmap
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QMainWindow, QPushButton, QVBoxLayout, QWidget

from gui.components.vision_panel import CinemaViewfinderLabel
from gui.styles import (
    COLOR_BG,
    COLOR_ERROR,
    COLOR_OFFLINE,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_SURFACE,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    FONT_BODY,
    FONT_MONO,
)
from gui.threads.video_thread import VideoThread


class VisionWindow(QMainWindow):
    """Detachable standalone Live Optic Feed HUD window."""

    window_closed = pyqtSignal()

    def __init__(self, thread=None) -> None:
        super().__init__()
        self.setWindowTitle("Dhatri — Live Optic Feed")
        self.resize(760, 560)
        self.setMinimumSize(480, 360)

        self.setStyleSheet(
            f"QMainWindow, QWidget#visionWinCentral {{ background-color: {COLOR_BG}; "
            f"color: {COLOR_TEXT_PRIMARY}; font-family: {FONT_BODY}; }}"
            f"QFrame#hudHeader {{ background-color: {COLOR_SURFACE}; "
            f"border-bottom: 1px solid rgba(255, 255, 255, 0.08); }}"
        )

        self.central_widget = QWidget()
        self.central_widget.setObjectName("visionWinCentral")
        self.setCentralWidget(self.central_widget)
        self.layout = QVBoxLayout(self.central_widget)
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.layout.setSpacing(0)

        hud_header = QFrame()
        hud_header.setObjectName("hudHeader")
        hud_header.setFixedHeight(44)
        header_layout = QHBoxLayout(hud_header)
        header_layout.setContentsMargins(16, 6, 16, 6)

        self.live_dot = QLabel("◌ OPTIC FEED")
        self.live_dot.setStyleSheet(
            f"color: {COLOR_OFFLINE}; font-family: {FONT_MONO}; font-size: 11px; "
            f"font-weight: 700; letter-spacing: 1.5px; border: none;"
        )
        header_layout.addWidget(self.live_dot)

        title_label = QLabel("YOLOE-26 + SCRFD-10GF + ARCFACE")
        title_label.setStyleSheet(
            f"color: {COLOR_TEXT_SECONDARY}; font-family: {FONT_MONO}; font-size: 10px; "
            f"letter-spacing: 1px; border: none;"
        )
        header_layout.addWidget(title_label)
        header_layout.addStretch(1)

        faces_btn = QPushButton("BIOMETRIC FACES")
        faces_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        faces_btn.setStyleSheet(
            f"QPushButton {{ background: rgba(56, 189, 248, 0.12); color: {COLOR_PRIMARY}; "
            f"border: 1px solid rgba(56, 189, 248, 0.45); border-radius: 2px; "
            f"padding: 4px 10px; font-family: {FONT_MONO}; font-size: 10px; font-weight: 600; }}"
            f"QPushButton:hover {{ background: rgba(56, 189, 248, 0.22); color: #ffffff; }}"
        )
        faces_btn.clicked.connect(self._open_face_enrollment)
        header_layout.addWidget(faces_btn)
        self.layout.addWidget(hud_header)

        self.video_label = CinemaViewfinderLabel()
        self.video_label.set_telemetry("SYNC", False, badge_text="INIT", accent_color=COLOR_SECONDARY)
        self.video_label.setText("CONNECTING TO OPTIC STREAM...")
        self.layout.addWidget(self.video_label, stretch=1)

        self.own_thread = thread is None
        if self.own_thread:
            self.thread = VideoThread()
            self.thread.frame_ready.connect(self.on_frame_ready)
            self.thread.status_signal.connect(self._on_status)
            self.thread.start()
        else:
            self.thread = thread
            self.thread.frame_ready.connect(self.on_frame_ready)
            if hasattr(self.thread, "status_signal"):
                self.thread.status_signal.connect(self._on_status)

    def apply_display_options(self) -> None:
        if hasattr(self.video_label, "set_display_options"):
            from config_manager import config

            self.video_label.set_display_options(
                mirror=bool(config.get("vision", "mirror_feed", True)),
                fit_mode=str(config.get("vision", "fit_mode", "contain")),
                overlay_style=str(config.get("vision", "overlay_style", "hud")),
            )

    @pyqtSlot()
    def on_frame_ready(self) -> None:
        if not self.thread:
            return
        pkt = self.thread.consume_latest_packet()
        if pkt is None:
            return
        self.video_label.set_frame_packet(pkt["frame"], pkt.get("annotations") or [])
        play_fps = float(pkt.get("display_fps") or pkt.get("capture_fps") or 0.0)
        inf_fps = float(pkt.get("inference_fps") or 0.0)
        fps_txt = f"{play_fps:.0f} FPS" if play_fps > 0 else "LIVE"
        ai_txt = f"AI {inf_fps:.0f}Hz" if (play_fps > 0 and inf_fps > 0) else ""
        self.video_label.set_telemetry(fps_txt, True, badge_text="REC", accent_color=COLOR_PRIMARY, ai_hz_text=ai_txt)

    @pyqtSlot(str, str)
    def _on_status(self, state: str, message: str) -> None:
        su = (state or "").upper()
        if su == "ONLINE":
            self.live_dot.setText("● LIVE OPTIC FEED")
            self.live_dot.setStyleSheet(
                f"color: {COLOR_PRIMARY}; font-family: {FONT_MONO}; font-size: 11px; "
                f"font-weight: 700; letter-spacing: 1.5px; border: none;"
            )
            self.video_label.set_telemetry("LIVE", True, badge_text="REC", accent_color=COLOR_PRIMARY)
        elif su in ("LOADING", "STARTING", "RECOVERING"):
            self.live_dot.setText("◐ INITIALIZING OPTICS")
            self.live_dot.setStyleSheet(
                f"color: {COLOR_SECONDARY}; font-family: {FONT_MONO}; font-size: 11px; "
                f"font-weight: 700; letter-spacing: 1.5px; border: none;"
            )
            self.video_label.set_telemetry("INIT", False, badge_text="INIT", accent_color=COLOR_SECONDARY)
        elif su in ("CAMERA_ERROR", "MODEL_ERROR", "ERROR"):
            self.live_dot.setText("! OPTIC FAULT")
            self.live_dot.setStyleSheet(
                f"color: {COLOR_ERROR}; font-family: {FONT_MONO}; font-size: 11px; "
                f"font-weight: 700; letter-spacing: 1.5px; border: none;"
            )
            self.video_label.clear()
            self.video_label.setText(message or "OPTIC STREAM UNAVAILABLE")
            self.video_label.set_telemetry("ERR", False, badge_text="ERR", accent_color=COLOR_ERROR)
        else:
            self.live_dot.setText("◌ OPTIC OFFLINE")
            self.live_dot.setStyleSheet(
                f"color: {COLOR_OFFLINE}; font-family: {FONT_MONO}; font-size: 11px; "
                f"font-weight: 700; letter-spacing: 1.5px; border: none;"
            )
            self.video_label.clear()
            self.video_label.setText("OPTIC FEED OFFLINE")
            self.video_label.set_telemetry("OFFLINE", False, badge_text="STANDBY", accent_color=COLOR_OFFLINE)

    @pyqtSlot(QImage)
    def update_image(self, qt_img: QImage) -> None:
        self.video_label.set_telemetry("LIVE", True, badge_text="REC", accent_color=COLOR_PRIMARY)
        self.video_label.set_qimage(qt_img)

    def _open_face_enrollment(self) -> None:
        from gui.components.face_enrollment_dialog import FaceEnrollmentDialog

        dlg = FaceEnrollmentDialog(self)
        dlg.exec()

    def closeEvent(self, event) -> None:
        if self.thread and self.thread.isRunning():
            try:
                self.thread.frame_ready.disconnect(self.on_frame_ready)
            except Exception:
                pass
            if hasattr(self.thread, "status_signal"):
                try:
                    self.thread.status_signal.disconnect(self._on_status)
                except Exception:
                    pass
            if self.own_thread:
                self.thread.stop()
                self.thread = None
        self.window_closed.emit()
        event.accept()
