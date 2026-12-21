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
)

from config_manager import config
from gui.components.fui_widgets import HudGlassFrame
from gui.components.optic_canvas import OpticCanvasWidget
from gui.service_state import (
    ServiceStatus,
    coerce_service_status,
    service_accent_color,
)
from gui.styles import (
    COLOR_BG,
    COLOR_ERROR,
    COLOR_OFFLINE,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_TEXT_MUTED,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    FONT_DISPLAY,
    FONT_MONO,
    mono_font_name,
)


class CinemaViewfinderLabel(OpticCanvasWidget):
    """OpticCanvasWidget configured with Dhatri VisionPanel defaults & live prefs."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.set_display_options(
            mirror=bool(config.get("vision", "mirror_feed", True)),
            fit_mode=str(config.get("vision", "fit_mode", "contain")),
            overlay_style=str(config.get("vision", "overlay_style", "hud")),
        )


class VisionPanel(HudGlassFrame):
    """Cinema Viewfinder Live Optic Feed panel docked inside Multimodal HUD."""

    detach_requested = pyqtSignal()
    close_requested = pyqtSignal()
    enroll_faces_requested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(
            corner_color=COLOR_OFFLINE,
            corner_alpha=125,
            corner_size=9,
            bg_alpha=120,
            parent=parent,
        )
        self.setObjectName("visionPanel")
        self.setMinimumWidth(260)
        self._service_status = ServiceStatus.OFFLINE
        self._detached = False

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(14, 12, 14, 12)
        main_layout.setSpacing(9)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 2)
        header.setSpacing(6)

        title = QLabel("LIVE OPTIC FEED")
        title.setStyleSheet(
            f"font-family: {FONT_DISPLAY}; font-size: 13px; font-weight: 600; "
            f"letter-spacing: 1.8px; color: {COLOR_TEXT_PRIMARY};"
        )
        header.addWidget(title)

        self.model_tag = QLabel()
        self.model_tag.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 0.8px; color: {COLOR_OFFLINE};"
        )
        self.refresh_model_tag()
        header.addWidget(self.model_tag)
        header.addStretch(1)

        faces_btn = QPushButton("FACES")
        faces_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        faces_btn.setToolTip("Open Biometric Face Enrollment & Identity Matrix")
        faces_btn.setStyleSheet(
            f"QPushButton {{ background: rgba(56, 189, 248, 0.10); color: {COLOR_PRIMARY}; "
            f"border: 1px solid rgba(56, 189, 248, 0.35); border-radius: 2px; "
            f"padding: 3px 8px; font-family: {FONT_MONO}; font-size: 10px; font-weight: 600; }}"
            f"QPushButton:hover {{ background: rgba(56, 189, 248, 0.22); color: #ffffff; }}"
        )
        faces_btn.clicked.connect(self.enroll_faces_requested.emit)
        header.addWidget(faces_btn)

        self.popout_btn = QPushButton("POP")
        self.popout_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.popout_btn.setEnabled(False)
        self.popout_btn.setToolTip("Available once Vision optic feed comes online")
        self.popout_btn.setStyleSheet(
            f"QPushButton {{ background: rgba(255, 255, 255, 0.04); color: {COLOR_TEXT_SECONDARY}; "
            f"border: 1px solid rgba(255, 255, 255, 0.10); border-radius: 2px; "
            f"padding: 3px 8px; font-family: {FONT_MONO}; font-size: 10px; }}"
            f"QPushButton:hover {{ color: {COLOR_PRIMARY}; border-color: {COLOR_PRIMARY}; }}"
            f"QPushButton:disabled {{ color: {COLOR_OFFLINE}; background: rgba(14, 18, 26, 0.30); "
            f"border-color: rgba(148, 163, 184, 0.15); }}"
        )
        self.popout_btn.clicked.connect(self.detach_requested.emit)
        header.addWidget(self.popout_btn)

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

        self.video_frame = QFrame()
        self.video_frame.setObjectName("visionFrame")
        self.video_frame.setStyleSheet(
            f"QFrame#visionFrame {{ background-color: {COLOR_BG}; "
            f"border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 2px; }}"
        )
        v_lay = QVBoxLayout(self.video_frame)
        v_lay.setContentsMargins(1, 1, 1, 1)

        self.video_label = CinemaViewfinderLabel()
        v_lay.addWidget(self.video_label)
        main_layout.addWidget(self.video_frame, stretch=1)

        tiles_row = QHBoxLayout()
        tiles_row.setSpacing(6)
        self.faces_tile = self._make_metric_tile("FACES", "--")
        self.objects_tile = self._make_metric_tile("OBJECTS", "--")
        self.latency_tile = self._make_metric_tile("LATENCY", "-- ms")
        tiles_row.addWidget(self.faces_tile[0], stretch=1)
        tiles_row.addWidget(self.objects_tile[0], stretch=1)
        tiles_row.addWidget(self.latency_tile[0], stretch=1)
        main_layout.addLayout(tiles_row)

        self.status_label = QLabel("Vision pipeline standing by.")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_OFFLINE}; border: none;"
        )
        main_layout.addWidget(self.status_label)

        vram_card = QFrame()
        vram_card.setObjectName("vramCard")
        vram_card.setStyleSheet(
            "QFrame#vramCard { background: rgba(255, 255, 255, 0.03); "
            "border: 1px solid rgba(245, 158, 11, 0.25); border-radius: 2px; }"
        )
        vr_lay = QVBoxLayout(vram_card)
        vr_lay.setContentsMargins(10, 7, 10, 7)
        vr_lay.setSpacing(5)

        vr_top = QHBoxLayout()
        self.vram_name_lbl = QLabel("GPU VRAM")
        self.vram_name_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_TEXT_MUTED}; "
            f"letter-spacing: 0.8px; border: none;"
        )
        vr_top.addWidget(self.vram_name_lbl)
        vr_top.addStretch(1)
        self.vram_val_lbl = QLabel("-- / -- GB")
        self.vram_val_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_SECONDARY}; "
            f"font-weight: 600; border: none;"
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
        box.setObjectName("metricTile")
        box.setStyleSheet(
            "QFrame#metricTile { background: rgba(255, 255, 255, 0.03); "
            "border: 1px solid rgba(255, 255, 255, 0.07); border-radius: 2px; }"
        )
        lay = QVBoxLayout(box)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(2)

        t_lbl = QLabel(title)
        t_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        t_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 9px; color: {COLOR_TEXT_MUTED}; "
            f"letter-spacing: 0.8px; border: none;"
        )
        lay.addWidget(t_lbl)

        v_lbl = QLabel(initial)
        v_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        v_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 12px; font-weight: 600; "
            f"color: {COLOR_OFFLINE}; border: none;"
        )
        lay.addWidget(v_lbl)
        return box, v_lbl

    def refresh_model_tag(self) -> None:
        cam_idx = config.get("vision", "camera_index", 0)
        model_name = str(config.get("vision", "yolo_model", "yoloe-26m-seg.pt"))
        short = "YOLOE-26" if "yoloe" in model_name.lower() else "YOLO26"
        self.model_tag.setText(f"{short} // CAM_{int(cam_idx):02d}")

    def set_service_state(self, status: ServiceStatus | str, message: str = "") -> None:
        st = coerce_service_status(status)
        self._service_status = st
        col = service_accent_color(st)
        self.set_visual_state(st)
        self.model_tag.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 0.8px; color: {col};"
        )
        is_on = st is ServiceStatus.ONLINE
        self.popout_btn.setEnabled(is_on and not self._detached)
        self.popout_btn.setToolTip(
            "Detach into standalone Vision HUD window"
            if is_on
            else "Available once Vision optic feed comes online"
        )
        for _, v_lbl in (self.faces_tile, self.objects_tile, self.latency_tile):
            v_lbl.setStyleSheet(
                f"font-family: {FONT_MONO}; font-size: 12px; font-weight: 600; "
                f"color: {COLOR_PRIMARY if is_on else col}; border: none;"
            )
        if not is_on:
            self.faces_tile[1].setText("--")
            self.objects_tile[1].setText("--")
            self.latency_tile[1].setText("-- ms")
            self.status_label.setStyleSheet(
                f"font-family: {FONT_MONO}; font-size: 10px; color: {col}; border: none;"
            )
            if message:
                self.status_label.setText(message)
        else:
            self.status_label.setStyleSheet(
                f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_TEXT_SECONDARY}; border: none;"
            )

    def set_detached_state(self, detached: bool) -> None:
        self._detached = bool(detached)
        if self._detached:
            self.video_label.clear()
            self.video_label.setText("DETACHED TO STANDALONE WINDOW")
            self.video_label.set_telemetry("EXT", False, badge_text="DETACH", accent_color=COLOR_PRIMARY)
            self.popout_btn.setEnabled(False)
        else:
            self.popout_btn.setEnabled(self._service_status is ServiceStatus.ONLINE)

    def apply_display_options(self) -> None:
        self.video_label.set_display_options(
            mirror=bool(config.get("vision", "mirror_feed", True)),
            fit_mode=str(config.get("vision", "fit_mode", "contain")),
            overlay_style=str(config.get("vision", "overlay_style", "hud")),
        )

    def update_frame_packet(self, packet: dict[str, Any]) -> None:
        if self._detached or not packet:
            return
        if self._service_status is not ServiceStatus.ONLINE:
            self.set_service_state(ServiceStatus.ONLINE, "Real-time object & face tracking active")
        self.video_label.set_frame_packet(packet["frame"], packet.get("annotations") or [])

    @pyqtSlot(QImage)
    def update_image(self, qt_img: QImage) -> None:
        if self._detached:
            return
        if self._service_status is not ServiceStatus.ONLINE:
            self.set_service_state(ServiceStatus.ONLINE, "Real-time object & face tracking active")
        self.video_label.set_qimage(qt_img)

    def update_live_telemetry(
        self,
        diag: Mapping[str, Any],
        broadcast: Mapping[str, Any],
        gpu_name: str,
        vram_used_gb: float,
        vram_total_gb: float,
        vram_pct: float,
    ) -> None:
        inf_fps = float(diag.get("effective_fps") or 0.0)
        play_fps = float(diag.get("display_fps") or diag.get("capture_fps") or 0.0)
        inf_ms = float(diag.get("inference_ms") or 0.0)
        diag_online = str(diag.get("status", "")).upper() == "ONLINE"
        is_online = diag_online or self._service_status is ServiceStatus.ONLINE

        if is_online and not self._detached:
            fps_txt = f"{play_fps:.0f} FPS" if play_fps > 0 else (f"{inf_fps:.0f} FPS" if inf_fps > 0 else "LIVE")
            ai_txt = f"AI {inf_fps:.0f}Hz" if (play_fps > 0 and inf_fps > 0) else ""
            self.video_label.set_telemetry(
                fps_txt,
                True,
                badge_text="REC",
                accent_color=COLOR_PRIMARY,
                ai_hz_text=ai_txt,
            )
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
        elif gpu_name == "PROBING...":
            self.vram_name_lbl.setText("GPU VRAM")
            self.vram_val_lbl.setText("PROBING...")
            self.vram_bar.setValue(0)
        else:
            self.vram_name_lbl.setText("COMPUTE MODE")
            self.vram_val_lbl.setText("CPU FALLBACK")
            self.vram_bar.setValue(0)

    def set_offline_state(self) -> None:
        self._detached = False
        self.video_label.clear()
        self.video_label.set_telemetry("OFFLINE", False, badge_text="STANDBY", accent_color=COLOR_OFFLINE)
        self.video_label.setText("OPTIC FEED OFFLINE")
        self.set_service_state(ServiceStatus.OFFLINE, "Vision pipeline standing by.")

    def set_status_state(self, state: str, message: str = "") -> None:
        state_u = (state or "").upper()
        if state_u in ("LOADING", "STARTING"):
            self.status_label.setText(message or "Initializing camera & models...")
            self.video_label.clear()
            self.video_label.setText("INITIALIZING OPTIC STREAM...")
            self.video_label.set_telemetry("INIT", False, badge_text="INIT", accent_color=COLOR_SECONDARY)
            self.set_service_state(ServiceStatus.LOADING, message or "Initializing camera & models...")
        elif state_u == "RECOVERING":
            self.status_label.setText(message or "Reconnecting camera...")
            self.video_label.clear()
            self.video_label.setText("RECONNECTING OPTIC STREAM...")
            self.video_label.set_telemetry("SYNC", False, badge_text="SYNC", accent_color=COLOR_SECONDARY)
            self.set_service_state(ServiceStatus.LOADING, message or "Reconnecting camera...")
        elif state_u in ("CAMERA_ERROR", "MODEL_ERROR", "ERROR"):
            self.status_label.setText(message or "Vision error")
            self.video_label.clear()
            self.video_label.setText(message or "OPTIC STREAM UNAVAILABLE")
            self.video_label.set_telemetry("ERR", False, badge_text="ERR", accent_color=COLOR_ERROR)
            self.set_service_state(ServiceStatus.ERROR, message or "Vision error")
        elif state_u == "OFFLINE":
            self.set_offline_state()
        elif state_u == "ONLINE":
            self.status_label.setText(message or "Real-time object & face tracking active")
            self.video_label.set_telemetry("LIVE", True, badge_text="REC", accent_color=COLOR_PRIMARY)
            self.set_service_state(ServiceStatus.ONLINE, message or "Real-time object & face tracking active")
