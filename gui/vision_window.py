"""Standalone Detachable CyberLife FUI Vision Window."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QCursor, QImage, QPixmap
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QMainWindow, QPushButton, QVBoxLayout, QWidget

from gui.components.vision_panel import CinemaViewfinderLabel
from gui.styles import COLOR_BG, COLOR_PRIMARY, COLOR_SURFACE, COLOR_TEXT_PRIMARY, COLOR_TEXT_SECONDARY, FONT_BODY, FONT_MONO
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
            f"QMainWindow, QWidget {{ background-color: {COLOR_BG}; color: {COLOR_TEXT_PRIMARY}; font-family: {FONT_BODY}; }}"
            f"QFrame#hudHeader {{ background-color: {COLOR_SURFACE}; border-bottom: 1px solid rgba(255, 255, 255, 0.08); }}"
        )

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        self.layout = QVBoxLayout(self.central_widget)
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.layout.setSpacing(0)

        hud_header = QFrame()
        hud_header.setObjectName("hudHeader")
        hud_header.setFixedHeight(44)
        header_layout = QHBoxLayout(hud_header)
        header_layout.setContentsMargins(16, 6, 16, 6)

        live_dot = QLabel("● LIVE OPTIC FEED")
        live_dot.setStyleSheet(
            f"color: {COLOR_PRIMARY}; font-family: {FONT_MONO}; font-size: 11px; font-weight: 700; letter-spacing: 1.5px;"
        )
        header_layout.addWidget(live_dot)

        title_label = QLabel("YOLOE-26 + SCRFD-10GF + ARCFACE-R50")
        title_label.setStyleSheet(
            f"color: {COLOR_TEXT_SECONDARY}; font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1px;"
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
        self.video_label.set_telemetry("LIVE", True)
        self.layout.addWidget(self.video_label, stretch=1)

        self.own_thread = thread is None
        if self.own_thread:
            self.thread = VideoThread()
            self.thread.change_pixmap_signal.connect(self.update_image)
            self.thread.start()
        else:
            self.thread = thread
            self.thread.change_pixmap_signal.connect(self.update_image)

    @pyqtSlot(QImage)
    def update_image(self, qt_img: QImage) -> None:
        pixmap = QPixmap.fromImage(qt_img)
        scaled_pixmap = pixmap.scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.video_label.setPixmap(scaled_pixmap)

    def _open_face_enrollment(self) -> None:
        from gui.components.face_enrollment_dialog import FaceEnrollmentDialog

        dlg = FaceEnrollmentDialog(self)
        dlg.exec()

    def closeEvent(self, event) -> None:
        if self.thread and self.thread.isRunning():
            try:
                self.thread.change_pixmap_signal.disconnect(self.update_image)
            except Exception:
                pass
            if self.own_thread:
                self.thread.stop()
                self.thread = None
        self.window_closed.emit()
        event.accept()
