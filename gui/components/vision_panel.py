"""Cinema Viewfinder Live Optic Feed HUD (Screen 2 Right Column)."""

from __future__ import annotations

from typing import Any, Mapping

from PyQt6.QtCore import QRectF, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QColor, QCursor, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from config_manager import config
from gui.components.fui_widgets import HudGlassFrame
from gui.styles import (
    COLOR_BG,
    COLOR_ERROR,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_TEXT_MUTED,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    FONT_DISPLAY,
    FONT_MONO,
)


class CinemaViewfinderLabel(QLabel):
    """Camera feed label with cinema crop marks, REC pill, and FPS badge overlay."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._fps_text = "30 FPS"
        self._is_live = False
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setText("ACQUIRING OPTIC STREAM...")
        self.setStyleSheet(
            f"background-color: {COLOR_BG}; color: {COLOR_TEXT_MUTED}; "
            f"font-family: {FONT_MONO}; font-size: 11px; letter-spacing: 1px;"
        )
        self.setMinimumHeight(210)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_telemetry(self, fps_text: str, is_live: bool) -> None:
        self._fps_text = fps_text
        self._is_live = is_live
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = self.rect()
        m = 10
        arm = 12

        # Delicate white cinema corner crop marks
        painter.setPen(QPen(QColor(255, 255, 255, 190), 1.1))
        painter.drawLine(m, m, m + arm, m)
        painter.drawLine(m, m, m, m + arm)
        painter.drawLine(r.width() - m - arm, m, r.width() - m, m)
        painter.drawLine(r.width() - m, m, r.width() - m, m + arm)
        painter.drawLine(m, r.height() - m - arm, m, r.height() - m)
        painter.drawLine(m, r.height() - m, m + arm, r.height() - m)
        painter.drawLine(r.width() - m - arm, r.height() - m, r.width() - m, r.height() - m)
        painter.drawLine(r.width() - m, r.height() - m - arm, r.width() - m, r.height() - m)

        # Top-Left REC badge
        rec_rect = QRectF(18, 16, 56, 20)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(7, 9, 13, 195))
        painter.drawRoundedRect(rec_rect, 3, 3)

        dot_col = QColor(COLOR_ERROR if self._is_live else COLOR_TEXT_MUTED)
        painter.setBrush(dot_col)
        painter.drawEllipse(QRectF(25, 23, 6, 6))

        font = painter.font()
        font.setFamily("JetBrains Mono")
        font.setPixelSize(10)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor(COLOR_TEXT_PRIMARY))
        painter.drawText(QRectF(35, 16, 36, 20), Qt.AlignmentFlag.AlignVCenter, "REC")

        # Top-Right FPS badge
        fps_rect = QRectF(r.width() - 78, 16, 60, 20)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(7, 9, 13, 200))
        painter.drawRoundedRect(fps_rect, 3, 3)
        painter.setPen(QColor(COLOR_PRIMARY))
        painter.drawText(fps_rect, Qt.AlignmentFlag.AlignCenter, self._fps_text)


class VisionPanel(HudGlassFrame):
    """Cinema Viewfinder Live Optic Feed panel docked inside Multimodal HUD."""

    detach_requested = pyqtSignal()
    close_requested = pyqtSignal()
    enroll_faces_requested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(corner_color=COLOR_PRIMARY, corner_alpha=180, corner_size=9, bg_alpha=145, parent=parent)
        self.setObjectName("visionPanel")

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(16, 14, 16, 14)
        main_layout.setSpacing(10)

        # HUD Header
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 4)
        header.setSpacing(8)

        title = QLabel("LIVE OPTIC FEED")
        title.setStyleSheet(
            f"font-family: {FONT_DISPLAY}; font-size: 13px; font-weight: 600; "
            f"letter-spacing: 2px; color: {COLOR_TEXT_PRIMARY};"
        )
        header.addWidget(title)

        self.model_tag = QLabel()
        self.model_tag.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1px; color: {COLOR_PRIMARY};"
        )
        self.refresh_model_tag()
        header.addWidget(self.model_tag)
        header.addStretch(1)

        faces_btn = QPushButton("FACES")
        faces_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        faces_btn.setToolTip("Open Biometric Face Enrollment & Identity Matrix")
        faces_btn.setStyleSheet(
            f"QPushButton {{ background: rgba(56, 189, 248, 0.12); color: {COLOR_PRIMARY}; "
            f"border: 1px solid rgba(56, 189, 248, 0.4); border-radius: 2px; "
            f"padding: 3px 8px; font-family: {FONT_MONO}; font-size: 10px; font-weight: 600; }}"
            f"QPushButton:hover {{ background: rgba(56, 189, 248, 0.22); color: #ffffff; }}"
        )
        faces_btn.clicked.connect(self.enroll_faces_requested.emit)
        header.addWidget(faces_btn)

        popout_btn = QPushButton("POP")
        popout_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        popout_btn.setToolTip("Detach into standalone Vision HUD window")
        popout_btn.setStyleSheet(
            f"QPushButton {{ background: rgba(255, 255, 255, 0.04); color: {COLOR_TEXT_SECONDARY}; "
            f"border: 1px solid rgba(255, 255, 255, 0.1); border-radius: 2px; "
            f"padding: 3px 8px; font-family: {FONT_MONO}; font-size: 10px; }}"
            f"QPushButton:hover {{ color: {COLOR_PRIMARY}; border-color: {COLOR_PRIMARY}; }}"
        )
        popout_btn.clicked.connect(self.detach_requested.emit)
        header.addWidget(popout_btn)

        close_btn = QPushButton("✕")
        close_btn.setFixedSize(22, 22)
        close_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        close_btn.setToolTip("Turn off Vision (Ctrl+Shift+V)")
        close_btn.setStyleSheet(
            f"QPushButton {{ background: transparent; color: {COLOR_TEXT_MUTED}; border: none; "
            f"font-size: 12px; font-weight: bold; padding: 0px; }}"
            f"QPushButton:hover {{ color: {COLOR_ERROR}; }}"
        )
        close_btn.clicked.connect(self.close_requested.emit)
        header.addWidget(close_btn)
        main_layout.addLayout(header)

        div = QFrame()
        div.setFixedHeight(1)
        div.setStyleSheet("background: rgba(255, 255, 255, 0.08); border: none;")
        main_layout.addWidget(div)

        # Cinema Camera Frame
        self.video_frame = QFrame()
        self.video_frame.setStyleSheet(
            f"QFrame {{ background-color: {COLOR_BG}; border: 1px solid rgba(255, 255, 255, 0.08); }}"
        )
        v_lay = QVBoxLayout(self.video_frame)
        v_lay.setContentsMargins(1, 1, 1, 1)

        self.video_label = CinemaViewfinderLabel()
        v_lay.addWidget(self.video_label)
        main_layout.addWidget(self.video_frame, stretch=1)

        # 3 Compact Glass Metric Tiles
        tiles_row = QHBoxLayout()
        tiles_row.setSpacing(8)
        self.faces_tile = self._make_metric_tile("FACES VERIFIED", "0")
        self.objects_tile = self._make_metric_tile("OBJECTS TRACKED", "0")
        self.latency_tile = self._make_metric_tile("LATENCY", "-- ms")
        tiles_row.addWidget(self.faces_tile[0], stretch=1)
        tiles_row.addWidget(self.objects_tile[0], stretch=1)
        tiles_row.addWidget(self.latency_tile[0], stretch=1)
        main_layout.addLayout(tiles_row)

        # Live detected entities strip
        self.status_label = QLabel("Standing by for optic detections...")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_TEXT_SECONDARY};"
        )
        main_layout.addWidget(self.status_label)

        # Slim Bottom VRAM Allocation Bar (matches Screen 2)
        vram_card = QFrame()
        vram_card.setStyleSheet(
            "QFrame { background: rgba(255, 255, 255, 0.03); "
            "border: 1px solid rgba(245, 158, 11, 0.25); border-radius: 2px; }"
        )
        vr_lay = QVBoxLayout(vram_card)
        vr_lay.setContentsMargins(10, 8, 10, 8)
        vr_lay.setSpacing(5)

        vr_top = QHBoxLayout()
        self.vram_name_lbl = QLabel("GPU VRAM")
        self.vram_name_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_TEXT_MUTED}; letter-spacing: 1px;"
        )
        vr_top.addWidget(self.vram_name_lbl)
        vr_top.addStretch(1)
        self.vram_val_lbl = QLabel("-- / -- GB")
        self.vram_val_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_SECONDARY}; font-weight: 600;"
        )
        vr_top.addWidget(self.vram_val_lbl)
        vr_lay.addLayout(vr_top)

        self.vram_bar = QProgressBar()
        self.vram_bar.setRange(0, 100)
        self.vram_bar.setValue(0)
        self.vram_bar.setTextVisible(False)
        self.vram_bar.setFixedHeight(4)
        self.vram_bar.setStyleSheet(
            f"QProgressBar {{ background: {COLOR_BG}; border: none; }}"
            f"QProgressBar::chunk {{ background: {COLOR_SECONDARY}; }}"
        )
        vr_lay.addWidget(self.vram_bar)
        main_layout.addWidget(vram_card)

    def _make_metric_tile(self, title: str, initial: str) -> tuple[QFrame, QLabel]:
        box = QFrame()
        box.setStyleSheet(
            "QFrame { background: rgba(255, 255, 255, 0.03); "
            "border: 1px solid rgba(255, 255, 255, 0.06); border-radius: 2px; }"
        )
        lay = QVBoxLayout(box)
        lay.setContentsMargins(8, 7, 8, 7)
        lay.setSpacing(2)

        t_lbl = QLabel(title)
        t_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        t_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 9px; color: {COLOR_TEXT_MUTED}; letter-spacing: 0.8px;"
        )
        lay.addWidget(t_lbl)

        v_lbl = QLabel(initial)
        v_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 12px; font-weight: 600; color: {COLOR_PRIMARY};"
        )
        lay.addWidget(v_lbl)
        return box, v_lbl

    def refresh_model_tag(self) -> None:
        cam_idx = config.get("vision", "camera_index", 0)
        model_name = str(config.get("vision", "yolo_model", "yoloe-26m-seg.pt"))
        short = "YOLOE-26" if "yoloe" in model_name.lower() else "YOLO26"
        self.model_tag.setText(f"{short} // CAM_{int(cam_idx):02d}")

    @pyqtSlot(QImage)
    def update_image(self, qt_img: QImage) -> None:
        pixmap = QPixmap.fromImage(qt_img)
        scaled_pixmap = pixmap.scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.video_label.setPixmap(scaled_pixmap)

    def update_live_telemetry(
        self,
        diag: Mapping[str, Any],
        broadcast: Mapping[str, Any],
        gpu_name: str,
        vram_used_gb: float,
        vram_total_gb: float,
        vram_pct: float,
    ) -> None:
        fps = float(diag.get("effective_fps") or 0.0)
        inf_ms = float(diag.get("inference_ms") or 0.0)
        is_online = str(diag.get("status", "")).upper() == "ONLINE"
        self.video_label.set_telemetry(f"{fps:.0f} FPS" if fps > 0 else "LIVE", is_online)

        faces = broadcast.get("recognized_faces") or []
        obj_counts = broadcast.get("object_counts") or {}
        total_objs = sum(int(v) for v in obj_counts.values()) if isinstance(obj_counts, dict) else 0

        self.faces_tile[1].setText(str(len(faces)))
        self.objects_tile[1].setText(str(total_objs))
        self.latency_tile[1].setText(f"{inf_ms:.0f} ms" if inf_ms > 0 else "-- ms")

        parts = []
        if faces:
            parts.append("Faces: " + ", ".join(str(f) for f in faces))
        if obj_counts:
            top_objs = [f"{k}×{v}" if v > 1 else str(k) for k, v in list(obj_counts.items())[:4]]
            parts.append("Objects: " + ", ".join(top_objs))
        if parts:
            self.status_label.setText(" · ".join(parts))

        if vram_total_gb > 0:
            self.vram_name_lbl.setText(f"{gpu_name} VRAM")
            self.vram_val_lbl.setText(f"{vram_used_gb:.1f} / {vram_total_gb:.1f} GB")
            self.vram_bar.setValue(int(round(vram_pct)))
        else:
            self.vram_name_lbl.setText("COMPUTE MODE")
            self.vram_val_lbl.setText("CPU FALLBACK")
            self.vram_bar.setValue(0)

    def set_offline_state(self) -> None:
        self.video_label.clear()
        self.video_label.set_telemetry("0 FPS", False)
        self.video_label.setText("OPTIC FEED OFFLINE")
        self.faces_tile[1].setText("0")
        self.objects_tile[1].setText("0")
        self.latency_tile[1].setText("-- ms")
        self.status_label.setText("Vision pipeline standing by.")

    def set_status_state(self, state: str, message: str = "") -> None:
        state_u = (state or "").upper()
        if state_u == "RECOVERING":
            self.status_label.setText("Reconnecting camera...")
            self.video_label.setText("RECONNECTING OPTIC STREAM...")
            self.video_label.set_telemetry("SYNC", False)
        elif state_u in ("CAMERA_ERROR", "MODEL_ERROR"):
            self.status_label.setText(message or "Vision error")
            self.video_label.clear()
            self.video_label.setText(message or "OPTIC STREAM UNAVAILABLE")
            self.video_label.set_telemetry("ERR", False)
        elif state_u == "ONLINE":
            self.status_label.setText(message or "Real-time object & face tracking active")
            self.video_label.set_telemetry("LIVE", True)
