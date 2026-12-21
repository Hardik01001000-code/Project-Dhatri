"""CyberLife FUI Biometric Identity Matrix (Stitch Screen 4).

Provides:
- `BiometricMatrixView`: 62% / 38% live SCRFD 5-point landmark scanner & identity roster
- `FaceEnrollmentDialog`: FUI modal wrapper preserving the `faces_updated` API
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image, ImageOps
from PyQt6.QtCore import QPointF, QRectF, QSize, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QCursor,
    QIcon,
    QImage,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
)
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from config_manager import config
from gui.components.fui_widgets import FuiCanvasWidget, HudGlassFrame
from gui.styles import (
    COLOR_BG,
    COLOR_ERROR,
    COLOR_OFFLINE,
    COLOR_ON_PRIMARY,
    COLOR_PRIMARY,
    COLOR_PRIMARY_HOVER,
    COLOR_SECONDARY,
    COLOR_SUCCESS,
    COLOR_TEXT_MUTED,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    FONT_DISPLAY,
    FONT_MONO,
    mono_font_name,
)


def _bgr_to_pixmap(bgr: np.ndarray, max_w: int, max_h: int) -> QPixmap:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg).scaled(
        max(1, int(max_w)),
        max(1, int(max_h)),
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )


def _load_thumbnail_icon(filepath: str, size: int = 84) -> QIcon:
    try:
        with Image.open(filepath) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((size, size), Image.Resampling.LANCZOS)
            arr = np.asarray(img)
        h, w, ch = arr.shape
        qimg = QImage(arr.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        return QIcon(QPixmap.fromImage(qimg))
    except Exception:
        return QIcon()


class BiometricScannerLabel(QLabel):
    """16:9 biometric viewfinder painting corner crops, Face-Lock box, and 5-pt landmarks."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._inspection: Any = None
        self._frame_size: tuple[int, int] = (0, 0)
        self._is_live = False
        self._mirror = bool(config.get("vision", "mirror_feed", True))
        self._frame_ref: Optional[np.ndarray] = None
        self._qimage: Optional[QImage] = None
        self._placeholder_text = "OPTIC CAPTURE STANDBY — CLICK '▶ PREVIEW' TO INITIALIZE"
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(300, 210)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setStyleSheet(
            f"background-color: {COLOR_BG}; color: {COLOR_OFFLINE}; "
            f"font-family: {FONT_MONO}; font-size: 11px; letter-spacing: 0.8px; border: none;"
        )

    def set_display_options_from_config(self) -> None:
        self._mirror = bool(config.get("vision", "mirror_feed", True))

    def set_frame_bgr(self, bgr: np.ndarray) -> None:
        """Bind BGR frame directly to QImage without RGB conversion or QPixmap scaling."""
        if bgr is None or bgr.size == 0:
            return
        if not bgr.flags["C_CONTIGUOUS"]:
            bgr = np.ascontiguousarray(bgr)
        h, w, ch = bgr.shape
        if ch != 3:
            return
        self._frame_ref = bgr
        self._qimage = QImage(bgr.data, w, h, ch * w, QImage.Format.Format_BGR888)
        self._frame_size = (max(1, w), max(1, h))
        self.update()

    def set_scan_overlay(
        self,
        inspection: Any,
        frame_w: int,
        frame_h: int,
        is_live: bool,
    ) -> None:
        self._inspection = inspection
        self._frame_size = (max(1, frame_w), max(1, frame_h))
        self._is_live = is_live
        self.update()

    def set_idle(self) -> None:
        self._inspection = None
        self._frame_size = (0, 0)
        self._is_live = False
        self._frame_ref = None
        self._qimage = None
        self._placeholder_text = "OPTIC CAPTURE STANDBY — CLICK '▶ PREVIEW' TO INITIALIZE"
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(COLOR_BG))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = float(self.width())
        h = float(self.height())
        m = 12.0
        arm = 14.0

        from gui.components.optic_canvas import compute_fit_rects

        dst_rect: Optional[QRectF] = None
        if self._qimage is not None and not self._qimage.isNull():
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            src_rect, dst_rect = compute_fit_rects(
                self._qimage.width(), self._qimage.height(), w, h, "contain"
            )
            if self._mirror:
                painter.save()
                cx = dst_rect.center().x()
                painter.translate(cx, 0.0)
                painter.scale(-1.0, 1.0)
                painter.translate(-cx, 0.0)
                painter.drawImage(dst_rect, self._qimage, src_rect)
                painter.restore()
            else:
                painter.drawImage(dst_rect, self._qimage, src_rect)
        else:
            font_p = painter.font()
            font_p.setFamily(mono_font_name())
            font_p.setPixelSize(11)
            painter.setFont(font_p)
            painter.setPen(QColor(COLOR_OFFLINE))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._placeholder_text)

        # Cinema corner crop brackets
        crop_col = QColor(255, 255, 255, 195) if self._is_live else QColor(148, 163, 184, 90)
        painter.setPen(QPen(crop_col, 1.1))
        painter.drawLine(QPointF(m, m), QPointF(m + arm, m))
        painter.drawLine(QPointF(m, m), QPointF(m, m + arm))
        painter.drawLine(QPointF(w - m - arm, m), QPointF(w - m, m))
        painter.drawLine(QPointF(w - m, m), QPointF(w - m, m + arm))
        painter.drawLine(QPointF(m, h - m - arm), QPointF(m, h - m))
        painter.drawLine(QPointF(m, h - m), QPointF(m + arm, h - m))
        painter.drawLine(QPointF(w - m - arm, h - m), QPointF(w - m, h - m))
        painter.drawLine(QPointF(w - m, h - m - arm), QPointF(w - m, h - m))

        # Top-Left REC / STANDBY pill
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(7, 9, 13, 205))
        painter.drawRoundedRect(QRectF(22, 16, 102, 20), 3, 3)
        painter.setBrush(QColor(COLOR_ERROR if self._is_live else COLOR_OFFLINE))
        painter.drawEllipse(QRectF(29, 23, 6, 6))

        font = painter.font()
        font.setFamily(mono_font_name())
        font.setPixelSize(10)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor(COLOR_TEXT_PRIMARY if self._is_live else COLOR_OFFLINE))
        painter.drawText(
            QRectF(40, 16, 80, 20),
            Qt.AlignmentFlag.AlignVCenter,
            "REC // LIVE" if self._is_live else "STANDBY",
        )

        # Top-Right Resolution badge
        res_rect = QRectF(w - 110, 16, 88, 20)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(7, 9, 13, 205))
        painter.drawRoundedRect(res_rect, 3, 3)
        painter.setPen(QColor(COLOR_PRIMARY if self._is_live else COLOR_OFFLINE))
        fw, fh = self._frame_size
        res_txt = f"{fw}×{fh}" if (self._is_live and fw > 0 and fh > 0) else "-- × --"
        painter.drawText(res_rect, Qt.AlignmentFlag.AlignCenter, res_txt)

        # Live SCRFD Face-Lock Box + 5-Point Landmarks mapped cleanly to displayed frame rect
        info = self._inspection
        if info is None or info.best_box is None or dst_rect is None:
            return

        ox = dst_rect.left()
        oy = dst_rect.top()
        pw = dst_rect.width()
        ph = dst_rect.height()
        sx = pw / float(fw)
        sy = ph / float(fh)

        x1, y1, x2, y2 = info.best_box
        if self._mirror:
            x1, x2 = fw - x2, fw - x1
        bx1 = ox + x1 * sx
        by1 = oy + y1 * sy
        bx2 = ox + x2 * sx
        by2 = oy + y2 * sy
        box_rect = QRectF(bx1, by1, max(12.0, bx2 - bx1), max(12.0, by2 - by1))

        accent = COLOR_PRIMARY if info.high_quality else (COLOR_SECONDARY if info.acceptable else COLOR_ERROR)
        col = QColor(accent)
        col.setAlpha(210)

        # Face-Lock Box + Corner Ticks
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(col.red(), col.green(), col.blue(), 130), 1.0))
        painter.drawRect(box_rect)

        t_arm = 11.0
        painter.setPen(QPen(col, 2.0))
        painter.drawLine(QPointF(bx1, by1), QPointF(bx1 + t_arm, by1))
        painter.drawLine(QPointF(bx1, by1), QPointF(bx1, by1 + t_arm))
        painter.drawLine(QPointF(bx2 - t_arm, by1), QPointF(bx2, by1))
        painter.drawLine(QPointF(bx2, by1), QPointF(bx2, by1 + t_arm))
        painter.drawLine(QPointF(bx1, by2 - t_arm), QPointF(bx1, by2))
        painter.drawLine(QPointF(bx1, by2), QPointF(bx1 + t_arm, by2))
        painter.drawLine(QPointF(bx2 - t_arm, by2), QPointF(bx2, by2))
        painter.drawLine(QPointF(bx2, by2 - t_arm), QPointF(bx2, by2))

        # Face-Locked Pill cleanly above box
        pill_y = max(40.0, by1 - 24.0)
        badge_rect = QRectF(bx1, pill_y, 134, 19)
        painter.setPen(QPen(col, 1.0))
        painter.setBrush(QColor(7, 9, 13, 225))
        painter.drawRoundedRect(badge_rect, 2, 2)
        painter.setPen(col)
        painter.drawText(
            badge_rect,
            Qt.AlignmentFlag.AlignCenter,
            f"FACE LOCKED · {info.det_score:.2f}",
        )

        # 5-Point SCRFD Landmarks (Left Eye, Right Eye, Nose, Mouth L, Mouth R)
        kps = getattr(info, "best_kps", None)
        if kps is not None and len(kps) == 5:
            pts = [
                QPointF(ox + ((float(fw) - float(pt[0])) if self._mirror else float(pt[0])) * sx, oy + float(pt[1]) * sy)
                for pt in kps
            ]
            tri_pen = QPen(QColor(56, 189, 248, 170), 1.0)
            tri_pen.setDashPattern([3.0, 3.0])
            painter.setPen(tri_pen)
            painter.drawPolygon(QPolygonF([pts[0], pts[1], pts[2]]))
            painter.drawLine(pts[3], pts[4])

            painter.setPen(Qt.PenStyle.NoPen)
            for idx, pt in enumerate(pts):
                painter.setBrush(QColor(COLOR_SECONDARY if idx == 2 else COLOR_PRIMARY))
                painter.drawEllipse(pt, 2.8, 2.8)


class _FaceInspectWorker(QThread):
    """Background worker keeping SCRFD/FIQA/HeadPose inference off the PyQt6 UI thread."""

    inspected = pyqtSignal(object, int, int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._pending: Optional[np.ndarray] = None
        self._running = True

    def submit(self, frame: np.ndarray) -> None:
        # Drop stale frame; keep only the newest preview frame
        self._pending = frame

    def stop(self) -> None:
        self._running = False
        self.wait(1500)

    def run(self) -> None:
        while self._running:
            frame = self._pending
            if frame is None:
                self.msleep(20)
                continue
            self._pending = None
            try:
                from vision_microservice import main_vision_service as vms

                info = vms.inspect_face_frame(frame, compute_embedding=False)
                fh, fw = frame.shape[:2]
                self.inspected.emit(info, fw, fh)
            except Exception:
                self.msleep(40)


_GUIDED_POSES: tuple[tuple[str, str], ...] = (
    ("frontal", "Look straight at the camera"),
    ("left", "Turn head slightly LEFT (~20–30°)"),
    ("right", "Turn head slightly RIGHT (~20–30°)"),
    ("up", "Tilt chin slightly UP"),
    ("down", "Tilt chin slightly DOWN"),
)


class BiometricMatrixView(QWidget):
    """62% / 38% Biometric Identity Matrix matching Stitch Screen 4."""

    faces_updated = pyqtSignal(int, int)

    def __init__(self, parent=None, auto_init: bool = True) -> None:
        super().__init__(parent)
        self._local_camera: Any = None
        self._last_raw_frame: Optional[np.ndarray] = None
        self._last_inspection: Any = None
        self._tick_counter = 0
        self._enrolled_people: List[Dict[str, Any]] = []
        self._upload_entries: List[Dict[str, Any]] = []
        self._unknown_paths: List[str] = []
        self._unknown_clusters: List[Dict[str, Any]] = []
        self._guided_active = False
        self._guided_step = 0
        self._guided_hold_ticks = 0
        self._inspect_worker = _FaceInspectWorker(self)
        self._inspect_worker.inspected.connect(self._on_inspection_ready)

        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self._build_ui()

        self._preview_timer = QTimer(self)
        self._preview_timer.setInterval(33)
        self._preview_timer.timeout.connect(self._on_preview_tick)

        if auto_init:
            self.refresh_all_data()
            self._maybe_autostart_preview()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 10, 18, 10)
        root.setSpacing(8)

        body = QHBoxLayout()
        body.setSpacing(18)

        # Left Stage (62%): Live Optic Capture + 4-Tile Telemetry Strip + Inline Enrollment Bar
        left = QWidget()
        l_lay = QVBoxLayout(left)
        l_lay.setContentsMargins(0, 0, 0, 0)
        l_lay.setSpacing(10)

        # Viewfinder Header
        vhdr = QHBoxLayout()
        title = QLabel("LIVE OPTIC CAPTURE")
        title.setStyleSheet(
            f"font-family: {FONT_DISPLAY}; font-size: 18px; font-weight: 600; "
            f"letter-spacing: 1.5px; color: {COLOR_TEXT_PRIMARY};"
        )
        vhdr.addWidget(title)

        cam_idx = int(config.get("vision", "camera_index", 0))
        sub = QLabel(f"5-POINT LANDMARK · CAM_{cam_idx:02d}")
        sub.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.5px; color: {COLOR_TEXT_MUTED};"
        )
        vhdr.addWidget(sub)
        vhdr.addStretch(1)

        self.quality_gate_lbl = QLabel("QUALITY GATE: STANDBY")
        self.quality_gate_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.5px; color: {COLOR_PRIMARY};"
        )
        vhdr.addWidget(self.quality_gate_lbl)
        l_lay.addLayout(vhdr)

        # Cinema Scanner Frame
        cam_frame = QFrame()
        cam_frame.setObjectName("bioCamFrame")
        cam_frame.setStyleSheet(
            f"QFrame#bioCamFrame {{ background: {COLOR_BG}; "
            f"border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 2px; }}"
        )
        cf_lay = QVBoxLayout(cam_frame)
        cf_lay.setContentsMargins(1, 1, 1, 1)
        self.scanner_label = BiometricScannerLabel()
        cf_lay.addWidget(self.scanner_label)
        l_lay.addWidget(cam_frame, stretch=1)

        # 4-Column Telemetry Strip
        strip = QHBoxLayout()
        strip.setSpacing(8)
        self.tile_sharp = self._make_stat_tile("SHARPNESS", "--", COLOR_PRIMARY)
        self.tile_pose = self._make_stat_tile("POSE ALIGN", "--", COLOR_TEXT_PRIMARY)
        self.tile_det = self._make_stat_tile("DET SCORE", "--", COLOR_SECONDARY)
        self.tile_embed = self._make_stat_tile("EMBEDDING", "512-D", COLOR_PRIMARY)
        for box in (self.tile_sharp[0], self.tile_pose[0], self.tile_det[0], self.tile_embed[0]):
            strip.addWidget(box, stretch=1)
        l_lay.addLayout(strip)

        # Two-Row Enrollment Bar (prevents cramped combo box and overflow at 980px)
        enroll_bar = HudGlassFrame(corner_color=COLOR_PRIMARY, corner_alpha=180, corner_size=8, bg_alpha=150)
        eb_root = QVBoxLayout(enroll_bar)
        eb_root.setContentsMargins(12, 10, 12, 10)
        eb_root.setSpacing(8)

        id_row = QHBoxLayout()
        id_row.setSpacing(10)
        lbl_id = QLabel("TARGET IDENTITY")
        lbl_id.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.2px; color: {COLOR_TEXT_MUTED};"
        )
        id_row.addWidget(lbl_id)

        self.name_combo = QComboBox()
        self.name_combo.setEditable(True)
        self.name_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        if self.name_combo.lineEdit() is not None:
            self.name_combo.lineEdit().setPlaceholderText("Enter name or choose existing identity...")
        id_row.addWidget(self.name_combo, stretch=1)
        eb_root.addLayout(id_row)

        eb_lay = QHBoxLayout()
        eb_lay.setSpacing(6)

        self.preview_btn = QPushButton("▶ PREVIEW")
        self.preview_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.preview_btn.clicked.connect(self._toggle_camera_preview)
        eb_lay.addWidget(self.preview_btn, stretch=1)

        self.capture_btn = QPushButton("CAPTURE + ENROLL")
        self.capture_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.capture_btn.setEnabled(False)
        self.capture_btn.setToolTip("Start preview and lock a clear face to enroll")
        self.capture_btn.setStyleSheet(
            f"QPushButton {{ background: {COLOR_PRIMARY}; color: {COLOR_ON_PRIMARY}; "
            f"border: none; border-radius: 2px; padding: 7px 12px; font-family: {FONT_MONO}; "
            f"font-size: 10px; font-weight: 700; letter-spacing: 0.8px; }}"
            f"QPushButton:hover {{ background: {COLOR_PRIMARY_HOVER}; }}"
            f"QPushButton:disabled {{ background: rgba(255, 255, 255, 0.06); color: {COLOR_OFFLINE}; "
            f"border: 1px solid rgba(148, 163, 184, 0.16); }}"
        )
        self.capture_btn.clicked.connect(self._capture_and_enroll)
        eb_lay.addWidget(self.capture_btn, stretch=1)

        self.guided_btn = QPushButton("5-POSE WIZARD")
        self.guided_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.guided_btn.setToolTip("Auto-capture frontal, left, right, up, and down poses once sharp")
        self.guided_btn.clicked.connect(self._toggle_guided_enrollment)
        eb_lay.addWidget(self.guided_btn, stretch=1)

        upload_btn = QPushButton("UPLOAD PHOTOS")
        upload_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        upload_btn.clicked.connect(self._choose_upload_photos)
        eb_lay.addWidget(upload_btn, stretch=1)
        eb_root.addLayout(eb_lay)

        l_lay.addWidget(enroll_bar)
        body.addWidget(left, stretch=60)

        # Right Identity Roster (40%)
        right_card = HudGlassFrame(corner_color=COLOR_PRIMARY, corner_alpha=185, corner_size=9, bg_alpha=150)
        right_card.setMinimumWidth(290)
        r_lay = QVBoxLayout(right_card)
        r_lay.setContentsMargins(14, 12, 14, 12)
        r_lay.setSpacing(8)

        tab_row = QHBoxLayout()
        tab_row.setSpacing(4)
        self.tab_known_btn = QPushButton("KNOWN [0]")
        self.tab_known_btn.setToolTip("Enrolled Known Identities")
        self.tab_unknown_btn = QPushButton("UNKNOWN [0]")
        self.tab_unknown_btn.setToolTip("Unassigned Unknown Face Captures")
        self.tab_upload_btn = QPushButton("UPLOADS [0]")
        self.tab_upload_btn.setToolTip("Queued Photo Uploads")
        for idx, tb in enumerate((self.tab_known_btn, self.tab_unknown_btn, self.tab_upload_btn)):
            tb.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            tb.clicked.connect(lambda _=False, i=idx: self._switch_roster_tab(i))
            tab_row.addWidget(tb)
        tab_row.addStretch(1)
        r_lay.addLayout(tab_row)

        tab_div = QFrame()
        tab_div.setFixedHeight(1)
        tab_div.setStyleSheet("background: rgba(255, 255, 255, 0.08); border: none;")
        r_lay.addWidget(tab_div)

        self.roster_stack = QStackedWidget()
        self.roster_stack.addWidget(self._build_known_tab())
        self.roster_stack.addWidget(self._build_unknown_tab())
        self.roster_stack.addWidget(self._build_upload_tab())
        r_lay.addWidget(self.roster_stack, stretch=1)

        # Roster Footer Note
        f_div = QFrame()
        f_div.setFixedHeight(1)
        f_div.setStyleSheet("background: rgba(255, 255, 255, 0.08); border: none;")
        r_lay.addWidget(f_div)

        rf_row = QHBoxLayout()
        self.db_size_lbl = QLabel("SQLITE CACHE: READY")
        self.db_size_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.2px; color: {COLOR_TEXT_MUTED};"
        )
        rf_row.addWidget(self.db_size_lbl)
        rf_row.addStretch(1)
        zero_lbl = QLabel("ZERO-CLOUD")
        zero_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.4px; color: {COLOR_PRIMARY};"
        )
        rf_row.addWidget(zero_lbl)
        r_lay.addLayout(rf_row)

        body.addWidget(right_card, stretch=40)
        root.addLayout(body, stretch=1)

        # Status Footer Banner
        self.status_banner = QLabel("Ready — Offline Biometric Engine (Multi-Model + FIQA + Head Pose).")
        self.status_banner.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1px; color: {COLOR_TEXT_SECONDARY};"
        )
        root.addWidget(self.status_banner)

        self._switch_roster_tab(0)

    def _make_stat_tile(self, title: str, initial: str, accent: str) -> tuple[HudGlassFrame, QLabel]:
        box = HudGlassFrame(corner_color=accent, corner_alpha=120, corner_size=6, top_accent_color=accent, bg_alpha=145)
        lay = QVBoxLayout(box)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(2)
        t = QLabel(title)
        t.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.2px; color: {COLOR_TEXT_MUTED};"
        )
        lay.addWidget(t)
        v = QLabel(initial)
        v.setStyleSheet(
            f"font-family: {FONT_DISPLAY}; font-size: 18px; font-weight: 600; color: {accent};"
        )
        lay.addWidget(v)
        return box, v

    def _build_known_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(0, 4, 0, 0)
        lay.setSpacing(8)

        self.people_list = QListWidget()
        self.people_list.setIconSize(QSize(44, 44))
        self.people_list.setStyleSheet(self._list_qss())
        self.people_list.currentRowChanged.connect(self._on_person_selected)
        lay.addWidget(self.people_list, stretch=2)

        ref_lbl = QLabel("REFERENCE PHOTOS")
        ref_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.4px; color: {COLOR_TEXT_MUTED};"
        )
        lay.addWidget(ref_lbl)

        self.photos_grid = QListWidget()
        self.photos_grid.setViewMode(QListWidget.ViewMode.IconMode)
        self.photos_grid.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.photos_grid.setIconSize(QSize(68, 68))
        self.photos_grid.setGridSize(QSize(86, 94))
        self.photos_grid.setWordWrap(True)
        self.photos_grid.setStyleSheet(self._list_qss())
        lay.addWidget(self.photos_grid, stretch=3)

        act_row = QHBoxLayout()
        act_row.setSpacing(6)
        use_btn = QPushButton("+ ADD SHOTS")
        use_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        use_btn.clicked.connect(self._use_selected_person_name)
        act_row.addWidget(use_btn)

        del_photo_btn = QPushButton("DELETE PHOTO")
        del_photo_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        del_photo_btn.clicked.connect(self._delete_selected_photo)
        act_row.addWidget(del_photo_btn)

        del_person_btn = QPushButton("REMOVE PERSON")
        del_person_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        del_person_btn.setStyleSheet(
            f"QPushButton {{ color: {COLOR_ERROR}; border-color: rgba(248, 113, 113, 0.35); }}"
            f"QPushButton:hover {{ background: rgba(248, 113, 113, 0.18); color: #ffffff; }}"
        )
        del_person_btn.clicked.connect(self._delete_selected_person)
        act_row.addWidget(del_person_btn)
        lay.addLayout(act_row)
        return tab

    def _build_unknown_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(0, 4, 0, 0)
        lay.setSpacing(8)

        top = QHBoxLayout()
        hdr = QLabel("AUTO-INGEST UNKNOWN CAPTURES")
        hdr.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.2px; color: {COLOR_SECONDARY};"
        )
        top.addWidget(hdr)
        top.addStretch(1)

        ref_btn = QPushButton("REFRESH")
        ref_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        ref_btn.clicked.connect(self._refresh_unknown_grid)
        top.addWidget(ref_btn)

        del_btn = QPushButton("DELETE")
        del_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        del_btn.clicked.connect(self._delete_selected_unknowns)
        top.addWidget(del_btn)
        lay.addLayout(top)

        self.unknown_grid = QListWidget()
        self.unknown_grid.setViewMode(QListWidget.ViewMode.IconMode)
        self.unknown_grid.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.unknown_grid.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.unknown_grid.setIconSize(QSize(80, 80))
        self.unknown_grid.setGridSize(QSize(102, 110))
        self.unknown_grid.setWordWrap(True)
        self.unknown_grid.setStyleSheet(self._list_qss())
        lay.addWidget(self.unknown_grid, stretch=1)

        promote_btn = QPushButton("✓ PROMOTE SELECTED TO TARGET IDENTITY")
        promote_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        promote_btn.setStyleSheet(
            f"QPushButton {{ background: transparent; border: 1px solid {COLOR_PRIMARY}; "
            f"color: {COLOR_PRIMARY}; font-family: {FONT_MONO}; font-size: 10px; font-weight: 600; padding: 8px; }}"
            f"QPushButton:hover {{ background: rgba(56, 189, 248, 0.14); }}"
        )
        promote_btn.clicked.connect(self._promote_selected_unknowns)
        lay.addWidget(promote_btn)

        promote_cluster_btn = QPushButton("⊕ PROMOTE BEST OF VISITOR CLUSTER")
        promote_cluster_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        promote_cluster_btn.clicked.connect(self._promote_best_cluster)
        lay.addWidget(promote_cluster_btn)
        return tab

    def _build_upload_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(0, 4, 0, 0)
        lay.setSpacing(8)

        top = QHBoxLayout()
        pick_btn = QPushButton("SELECT PHOTO(S)...")
        pick_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        pick_btn.clicked.connect(self._choose_upload_photos)
        top.addWidget(pick_btn)

        clr_btn = QPushButton("CLEAR QUEUE")
        clr_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        clr_btn.clicked.connect(self._clear_upload_queue)
        top.addWidget(clr_btn)
        top.addStretch(1)
        lay.addLayout(top)

        self.upload_list = QListWidget()
        self.upload_list.setIconSize(QSize(52, 52))
        self.upload_list.setStyleSheet(self._list_qss())
        lay.addWidget(self.upload_list, stretch=1)

        self.enroll_upload_btn = QPushButton("✓ ENROLL VALID PHOTO(S)")
        self.enroll_upload_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.enroll_upload_btn.setEnabled(False)
        self.enroll_upload_btn.setStyleSheet(
            f"QPushButton {{ background: {COLOR_PRIMARY}; color: {COLOR_ON_PRIMARY}; "
            f"font-family: {FONT_MONO}; font-size: 10px; font-weight: 700; padding: 8px; }}"
            f"QPushButton:disabled {{ background: rgba(255, 255, 255, 0.06); color: {COLOR_TEXT_MUTED}; }}"
        )
        self.enroll_upload_btn.clicked.connect(self._enroll_uploaded_photos)
        lay.addWidget(self.enroll_upload_btn)
        return tab

    @staticmethod
    def _list_qss() -> str:
        return (
            f"QListWidget {{ background: rgba(7, 9, 13, 0.55); color: {COLOR_TEXT_PRIMARY}; "
            f"border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 2px; padding: 4px; "
            f"font-family: {FONT_MONO}; font-size: 11px; }}"
            f"QListWidget::item {{ padding: 6px; border: 1px solid transparent; }}"
            f"QListWidget::item:selected {{ background: rgba(56, 189, 248, 0.14); "
            f"border: 1px solid rgba(56, 189, 248, 0.45); color: {COLOR_PRIMARY}; }}"
        )

    def _switch_roster_tab(self, idx: int) -> None:
        self.roster_stack.setCurrentIndex(idx)
        for i, btn in enumerate((self.tab_known_btn, self.tab_unknown_btn, self.tab_upload_btn)):
            active = i == idx
            if active:
                btn.setStyleSheet(
                    f"QPushButton {{ background: transparent; border: none; "
                    f"border-bottom: 2px solid {COLOR_PRIMARY}; color: {COLOR_PRIMARY}; "
                    f"font-family: {FONT_MONO}; font-size: 10px; font-weight: 700; padding: 6px 8px; }}"
                )
            else:
                btn.setStyleSheet(
                    f"QPushButton {{ background: transparent; border: none; "
                    f"color: {COLOR_TEXT_MUTED}; font-family: {FONT_MONO}; font-size: 10px; padding: 6px 8px; }}"
                    f"QPushButton:hover {{ color: {COLOR_TEXT_SECONDARY}; }}"
                )

    def _set_status(self, text: str, tone: str = "neutral") -> None:
        colors = {"ok": COLOR_SUCCESS, "warn": COLOR_SECONDARY, "err": COLOR_ERROR, "neutral": COLOR_TEXT_SECONDARY}
        self.status_banner.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 0.8px; color: {colors.get(tone, COLOR_TEXT_SECONDARY)};"
        )
        self.status_banner.setText(text)

    def _scan_known_faces_fallback(self) -> List[Dict[str, Any]]:
        known_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "vision_microservice",
            "known_faces",
        )
        entries: List[Dict[str, Any]] = []
        if not os.path.isdir(known_dir):
            return entries
        for name in sorted(os.listdir(known_dir)):
            pdir = os.path.join(known_dir, name)
            if not os.path.isdir(pdir):
                continue
            files = [
                os.path.join(pdir, f)
                for f in sorted(os.listdir(pdir))
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
            ]
            if files:
                entries.append({"name": name, "count": len(files), "templates": len(files), "files": files})
        return entries

    def _scan_unknown_faces_fallback(self, limit: int = 60) -> List[str]:
        unk_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "vision_microservice",
            "unknown_faces",
        )
        if not os.path.isdir(unk_dir):
            return []
        files = [
            os.path.join(unk_dir, f)
            for f in sorted(os.listdir(unk_dir), reverse=True)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        ]
        return files[:limit]

    def _target_person_name(self) -> str:
        return self.name_combo.currentText().strip()

    def refresh_all_data(self) -> None:
        self._refresh_known_people()
        self._refresh_unknown_grid()
        self._refresh_db_size()

    def _refresh_db_size(self) -> None:
        db_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "vision_microservice",
            "vision_memory.db",
        )
        if os.path.exists(db_path):
            mb = os.path.getsize(db_path) / (1024.0 * 1024.0)
            self.db_size_lbl.setText(f"SQLITE STORE: {mb:.2f} MB")

    def _refresh_known_people(self) -> None:
        try:
            from vision_microservice import main_vision_service as vms

            people = vms.list_enrolled_people()
        except Exception as exc:
            people = self._scan_known_faces_fallback()
            if not people:
                self._set_status(f"Face engine unavailable: {exc}", "err")
                return
            self._set_status("Loaded enrolled profiles from local directory (FaceEngine offline).", "warn")

        prev_person = (
            self.people_list.currentItem().data(Qt.ItemDataRole.UserRole)
            if self.people_list.currentItem()
            else None
        )
        prev_typed = self._target_person_name()

        self._enrolled_people = people
        self.tab_known_btn.setText(f"KNOWN [{len(people)}]")

        self.name_combo.blockSignals(True)
        self.name_combo.clear()
        for entry in people:
            self.name_combo.addItem(entry["name"])
        self.name_combo.setEditText(prev_typed)
        self.name_combo.blockSignals(False)

        self.people_list.blockSignals(True)
        self.people_list.clear()
        restore_row = 0
        for idx, entry in enumerate(people):
            weak_tag = "  [LOW-RES]" if entry.get("weak_profile") else ""
            label = (
                f"{str(entry['name']).upper()}   //   {entry['count']} SAMPLE"
                f"{'S' if entry['count'] != 1 else ''}{weak_tag}"
            )
            item = QListWidgetItem(label)
            if entry["files"]:
                item.setIcon(_load_thumbnail_icon(entry["files"][0], size=44))
            item.setData(Qt.ItemDataRole.UserRole, entry["name"])
            self.people_list.addItem(item)
            if prev_person and entry["name"] == prev_person:
                restore_row = idx
        self.people_list.blockSignals(False)

        if people:
            self.people_list.setCurrentRow(restore_row)
            self._on_person_selected(restore_row)
        else:
            self.photos_grid.clear()

        self.faces_updated.emit(len(people), sum(p["templates"] for p in people))

    def _on_person_selected(self, row: int) -> None:
        self.photos_grid.clear()
        if row < 0 or row >= len(self._enrolled_people):
            return
        entry = self._enrolled_people[row]
        for fpath in entry["files"]:
            item = QListWidgetItem(os.path.basename(fpath)[:14])
            item.setIcon(_load_thumbnail_icon(fpath, size=68))
            item.setData(Qt.ItemDataRole.UserRole, fpath)
            item.setToolTip(fpath)
            self.photos_grid.addItem(item)

    def _refresh_unknown_grid(self) -> None:
        try:
            from vision_microservice import main_vision_service as vms

            paths = vms.list_unknown_face_captures(limit=60)
        except Exception:
            paths = self._scan_unknown_faces_fallback(limit=60)

        self._unknown_paths = paths
        self.tab_unknown_btn.setText(f"UNKNOWN [{len(paths)}]")
        self.unknown_grid.clear()
        for fpath in paths:
            fname = os.path.basename(fpath)
            short_lbl = fname.replace("unknown_", "").rsplit(".", 1)[0][:15]
            item = QListWidgetItem(short_lbl)
            item.setIcon(_load_thumbnail_icon(fpath, size=80))
            item.setData(Qt.ItemDataRole.UserRole, fpath)
            item.setToolTip(fpath)
            self.unknown_grid.addItem(item)

    def _maybe_autostart_preview(self) -> None:
        try:
            from vision_microservice import main_vision_service as vms

            if vms.is_vision_active():
                self.start_preview()
        except Exception:
            pass

    def _toggle_camera_preview(self) -> None:
        if self._preview_timer.isActive():
            self.stop_preview()
        else:
            self.start_preview()

    def start_preview(self) -> None:
        try:
            from vision_microservice import main_vision_service as vms

            if not vms.is_vision_active():
                from vision_microservice.camera_manager import CameraManager

                cam_idx = int(config.get("vision", "camera_index", 0))
                cap_w = int(config.get("vision", "capture_width", 1280))
                cap_h = int(config.get("vision", "capture_height", 720))
                cam_backend = str(config.get("vision", "camera_backend", "auto"))
                self._local_camera = CameraManager(
                    camera_index=cam_idx,
                    target_width=cap_w,
                    target_height=cap_h,
                    backend=cam_backend,
                )
                if not self._local_camera.open():
                    self._local_camera = None
                    self._set_status(f"Could not open camera index {cam_idx}.", "err")
                    return

            self.scanner_label.set_display_options_from_config()
            self._tick_counter = 0
            if not self._inspect_worker.isRunning():
                self._inspect_worker = _FaceInspectWorker(self)
                self._inspect_worker.inspected.connect(self._on_inspection_ready)
                self._inspect_worker.start()
            self._preview_timer.start()
            self.preview_btn.setText("⏸ PAUSE")
            self._set_status("Biometric camera preview active (async scanner).", "ok")
        except Exception as exc:
            self._set_status(f"Failed to start preview: {exc}", "err")

    def _stop_local_camera(self) -> None:
        self._preview_timer.stop()
        self._guided_active = False
        self._inspect_worker.stop()
        if self._local_camera is not None:
            try:
                self._local_camera.close()
            except Exception:
                pass
            self._local_camera = None

    def stop_preview(self) -> None:
        self._stop_local_camera()
        self.preview_btn.setText("▶ PREVIEW")
        self.guided_btn.setText("5-POSE WIZARD")
        self.capture_btn.setEnabled(False)
        self.scanner_label.set_idle()
        self.quality_gate_lbl.setText("QUALITY GATE: STANDBY")

    def _toggle_guided_enrollment(self) -> None:
        if self._guided_active:
            self._guided_active = False
            self.guided_btn.setText("5-POSE WIZARD")
            self._set_status("Guided 5-pose capture cancelled.", "neutral")
            return
        if not self._target_person_name():
            self._set_status("Enter a target identity name before starting 5-pose capture.", "warn")
            return
        if not self._preview_timer.isActive():
            self.start_preview()
        self._guided_active = True
        self._guided_step = 0
        self._guided_hold_ticks = 0
        self.guided_btn.setText("STOP WIZARD")
        self._set_status(f"Step 1/5: {_GUIDED_POSES[0][1]}", "warn")

    def _on_preview_tick(self) -> None:
        try:
            from vision_microservice import main_vision_service as vms

            raw_frame: Optional[np.ndarray] = None
            if vms.is_vision_active():
                self._stop_local_camera_only()
                raw_frame = vms.get_latest_raw_frame()
            elif self._local_camera is not None:
                ok, frame = self._local_camera.read_frame()
                if ok and frame is not None:
                    raw_frame = frame
            if raw_frame is None or raw_frame is self._last_raw_frame:
                return

            self._last_raw_frame = raw_frame
            fh, fw = raw_frame.shape[:2]
            self._tick_counter += 1
            if self._tick_counter % 3 == 1:
                self._inspect_worker.submit(raw_frame.copy())

            self.scanner_label.set_frame_bgr(raw_frame)
            self.scanner_label.set_scan_overlay(self._last_inspection, fw, fh, True)
        except Exception as exc:
            self._set_status(f"Preview error: {exc}", "warn")

    def _on_inspection_ready(self, info: Any, fw: int, fh: int) -> None:
        self._last_inspection = info
        self.scanner_label.set_scan_overlay(info, fw, fh, True)
        if info is not None and info.best_box is not None:
            sharp_pct = min(100, int(round((info.sharpness / 150.0) * 100.0)))
            fiqa = float(getattr(info, "fiqa_score", 0.0))
            pose = str(getattr(info, "pose_bucket", "frontal")).upper()
            self.tile_sharp[1].setText(f"{sharp_pct}% · Q{fiqa:.2f}")
            self.tile_det[1].setText(f"{info.det_score:.2f}")
            self.tile_pose[1].setText(pose if getattr(info, "pose_yaw", None) is not None else ("OK" if info.acceptable else "ALIGN"))
            gate = "PASS" if info.high_quality else ("ACCEPTABLE" if info.acceptable else "HOLD")
            g_col = COLOR_SUCCESS if info.high_quality else (COLOR_SECONDARY if info.acceptable else COLOR_ERROR)
            self.quality_gate_lbl.setText(f"QUALITY GATE: {gate}")
            self.quality_gate_lbl.setStyleSheet(
                f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.5px; color: {g_col};"
            )
            self.capture_btn.setEnabled(bool(info.acceptable))
            if self._guided_active:
                self._tick_guided_wizard(info)
            else:
                self._set_status(info.status_text, "ok" if info.high_quality else ("warn" if info.acceptable else "err"))
        else:
            self.tile_sharp[1].setText("--")
            self.tile_det[1].setText("--")
            self.tile_pose[1].setText("NO FACE")
            self.quality_gate_lbl.setText("QUALITY GATE: SCANNING")
            self.capture_btn.setEnabled(False)
            self._guided_hold_ticks = 0
            if not self._guided_active:
                self._set_status(info.status_text if info else "No face detected", "warn")

    def _tick_guided_wizard(self, info: Any) -> None:
        if self._guided_step >= len(_GUIDED_POSES) or self._last_raw_frame is None:
            return
        target_pose, prompt = _GUIDED_POSES[self._guided_step]
        cur_pose = str(getattr(info, "pose_bucket", "frontal"))
        pose_ok = (getattr(info, "pose_yaw", None) is None) or (cur_pose == target_pose)
        if info.acceptable and pose_ok:
            self._guided_hold_ticks += 1
            self._set_status(
                f"Step {self._guided_step + 1}/{len(_GUIDED_POSES)} ({target_pose}): Hold steady... ({self._guided_hold_ticks}/3)",
                "ok",
            )
            if self._guided_hold_ticks >= 3:
                self._guided_hold_ticks = 0
                name = self._target_person_name()
                try:
                    from vision_microservice import main_vision_service as vms

                    vms.enroll_face_from_bgr(name, self._last_raw_frame, source_tag=target_pose, require_sharp=True)
                    self._guided_step += 1
                    self._refresh_known_people()
                    self._refresh_db_size()
                    self.name_combo.setEditText(name)
                    if self._guided_step >= len(_GUIDED_POSES):
                        self._guided_active = False
                        self.guided_btn.setText("5-POSE WIZARD")
                        self._set_status(f"5-pose enrollment complete for '{name}'!", "ok")
                    else:
                        nxt_prompt = _GUIDED_POSES[self._guided_step][1]
                        self._set_status(f"Captured! Step {self._guided_step + 1}/5: {nxt_prompt}", "warn")
                except Exception as exc:
                    self._set_status(f"Retry {target_pose}: {exc}", "warn")
        else:
            self._guided_hold_ticks = 0
            self._set_status(f"Step {self._guided_step + 1}/5: {prompt} (current={cur_pose})", "warn")

    def _stop_local_camera_only(self) -> None:
        if self._local_camera is not None:
            try:
                self._local_camera.close()
            except Exception:
                pass
            self._local_camera = None

    def _capture_and_enroll(self) -> None:
        if self._last_raw_frame is None:
            self._set_status("No camera frame captured yet.", "warn")
            return
        name = self._target_person_name()
        try:
            from vision_microservice import main_vision_service as vms

            res = vms.enroll_face_from_bgr(name, self._last_raw_frame, source_tag="cam")
            self._refresh_known_people()
            self._refresh_db_size()
            self.name_combo.setEditText(name)
            self._set_status(
                f"Enrolled snapshot for '{name}' ({res['people']} people, {res['templates']} templates).",
                "ok",
            )
        except Exception as exc:
            self._set_status(str(exc), "err")
            QMessageBox.warning(self, "Enrollment Notice", str(exc))

    def _choose_upload_photos(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Portrait Photos",
            "",
            "Images (*.png *.jpg *.jpeg *.webp)",
        )
        if not files:
            return

        try:
            from vision_microservice import main_vision_service as vms
            from vision_microservice.face_engine import _load_image_exif_bgr

            for fpath in files:
                if any(e["path"] == fpath for e in self._upload_entries):
                    continue
                bgr = _load_image_exif_bgr(fpath, max_dim=1280)
                info = vms.inspect_face_frame(bgr, compute_embedding=False)
                valid = info.face_count > 0
                status = f"READY ({info.det_score:.2f})" if valid else "NO FACE"
                self._upload_entries.append({"path": fpath, "valid": valid})
                item = QListWidgetItem(f"{os.path.basename(fpath)}  —  {status}")
                item.setIcon(_load_thumbnail_icon(fpath, size=52))
                item.setToolTip(fpath)
                self.upload_list.addItem(item)
            self.tab_upload_btn.setText(f"UPLOADS [{len(self._upload_entries)}]")
            self._switch_roster_tab(2)
        except Exception as exc:
            self._set_status(f"Failed inspecting photo: {exc}", "err")

        self.enroll_upload_btn.setEnabled(any(e["valid"] for e in self._upload_entries))

    def _clear_upload_queue(self) -> None:
        self._upload_entries.clear()
        self.upload_list.clear()
        self.tab_upload_btn.setText("UPLOADS [0]")
        self.enroll_upload_btn.setEnabled(False)

    def _enroll_uploaded_photos(self) -> None:
        name = self._target_person_name()
        valid_paths = [e["path"] for e in self._upload_entries if e["valid"]]
        if not valid_paths:
            self._set_status("No valid face photos in queue.", "warn")
            return
        try:
            from vision_microservice import main_vision_service as vms

            enrolled_count = 0
            errors: List[str] = []
            for fpath in valid_paths:
                try:
                    vms.enroll_face_from_file(name, fpath)
                    enrolled_count += 1
                except Exception as exc:
                    errors.append(f"{os.path.basename(fpath)}: {exc}")

            self._clear_upload_queue()
            self._refresh_known_people()
            self._refresh_db_size()
            self.name_combo.setEditText(name)
            self._switch_roster_tab(0)
            if enrolled_count > 0:
                msg = f"Enrolled {enrolled_count} photo(s) for '{name}'."
                if errors:
                    msg += f" ({len(errors)} skipped)"
                self._set_status(msg, "ok" if not errors else "warn")
            else:
                raise ValueError("; ".join(errors) or "Enrollment failed.")
        except Exception as exc:
            self._set_status(str(exc), "err")
            QMessageBox.warning(self, "Photo Enrollment", str(exc))

    def _selected_unknown_paths(self) -> List[str]:
        return [
            str(item.data(Qt.ItemDataRole.UserRole))
            for item in self.unknown_grid.selectedItems()
            if item.data(Qt.ItemDataRole.UserRole)
        ]

    def _promote_selected_unknowns(self) -> None:
        paths = self._selected_unknown_paths()
        if not paths:
            self._set_status("Select one or more unknown captures first.", "warn")
            return
        name = self._target_person_name()
        try:
            from vision_microservice import main_vision_service as vms

            res = vms.promote_unknown_faces(name, paths)
            promoted = len(res["promoted"])
            failed = len(res["failures"])
            self.refresh_all_data()
            self.name_combo.setEditText(name)
            if promoted > 0:
                self._set_status(
                    f"Promoted {promoted} capture(s) to '{name}'"
                    + (f" ({failed} skipped)." if failed else "."),
                    "ok" if failed == 0 else "warn",
                )
            else:
                msg = res["failures"][0][1] if res["failures"] else "Could not promote capture."
                self._set_status(msg, "err")
        except Exception as exc:
            self._set_status(str(exc), "err")
            QMessageBox.warning(self, "Promote Capture", str(exc))

    def _promote_best_cluster(self) -> None:
        paths = self._selected_unknown_paths()
        name = self._target_person_name()
        if not name:
            self._set_status("Enter a target identity name first.", "warn")
            return
        try:
            from vision_microservice import main_vision_service as vms

            clusters = vms.list_unknown_face_clusters()
            if not clusters:
                self._set_status("No unknown face clusters available.", "warn")
                return
            chosen = clusters[0]
            if paths:
                selected_set = {os.path.abspath(p) for p in paths}
                for cl in clusters:
                    if any(os.path.abspath(f) in selected_set for f in cl["files"]):
                        chosen = cl
                        break
            res = vms.promote_unknown_cluster(name, chosen["files"], max_pick=5)
            self.refresh_all_data()
            self.name_combo.setEditText(name)
            self._set_status(
                f"Promoted {len(res['promoted'])} best diverse shot(s) from Visitor #{chosen['cluster_id']} to '{name}'.",
                "ok" if res["promoted"] else "warn",
            )
        except Exception as exc:
            self._set_status(str(exc), "err")

    def _delete_selected_unknowns(self) -> None:
        paths = self._selected_unknown_paths()
        if not paths:
            self._set_status("Select captures to delete first.", "warn")
            return
        reply = QMessageBox.question(
            self,
            "Delete Unknown Captures",
            f"Delete {len(paths)} selected unlabeled capture(s)?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        try:
            from vision_microservice import main_vision_service as vms

            removed = vms.delete_unknown_faces(paths)
            self._refresh_unknown_grid()
            self._set_status(f"Deleted {removed} unlabeled capture(s).", "ok")
        except Exception as exc:
            self._set_status(f"Delete failed: {exc}", "err")

    def _use_selected_person_name(self) -> None:
        item = self.people_list.currentItem()
        if item is not None:
            name = str(item.data(Qt.ItemDataRole.UserRole) or "")
            if name:
                self.name_combo.setEditText(name)
                self._set_status(f"Target identity set to '{name}'.", "neutral")

    def _delete_selected_photo(self) -> None:
        p_item = self.people_list.currentItem()
        ph_item = self.photos_grid.currentItem()
        if p_item is None or ph_item is None:
            self._set_status("Select a person and one of their photos first.", "warn")
            return
        person_name = str(p_item.data(Qt.ItemDataRole.UserRole))
        fpath = str(ph_item.data(Qt.ItemDataRole.UserRole))
        reply = QMessageBox.question(
            self,
            "Delete Reference Photo",
            f"Remove '{os.path.basename(fpath)}' from '{person_name}'?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        try:
            from vision_microservice import main_vision_service as vms

            vms.delete_enrolled_photo(person_name, fpath)
            self._refresh_known_people()
            self._set_status(f"Deleted photo from '{person_name}'.", "ok")
        except Exception as exc:
            self._set_status(str(exc), "err")

    def _delete_selected_person(self) -> None:
        p_item = self.people_list.currentItem()
        if p_item is None:
            self._set_status("Select a person to remove.", "warn")
            return
        person_name = str(p_item.data(Qt.ItemDataRole.UserRole))
        reply = QMessageBox.question(
            self,
            "Remove Enrolled Person",
            f"Remove '{person_name}' and all their enrolled face photos?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        try:
            from vision_microservice import main_vision_service as vms

            vms.delete_enrolled_person(person_name)
            self._refresh_known_people()
            self._set_status(f"Removed '{person_name}' from known faces.", "ok")
        except Exception as exc:
            self._set_status(str(exc), "err")


class FaceEnrollmentDialog(QDialog):
    """FUI modal wrapper around BiometricMatrixView preserving the faces_updated API."""

    faces_updated = pyqtSignal(int, int)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Dhatri — Biometric Identity Matrix")
        self.resize(1120, 740)
        self.setMinimumSize(900, 620)
        self.setStyleSheet(f"QDialog {{ background-color: {COLOR_BG}; }}")

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        canvas = FuiCanvasWidget()
        c_lay = QVBoxLayout(canvas)
        c_lay.setContentsMargins(10, 10, 10, 10)
        c_lay.setSpacing(4)

        top = QHBoxLayout()
        top.setContentsMargins(12, 4, 12, 0)
        title = QLabel("DHATRI // BIOMETRIC_MATRIX")
        title.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 11px; letter-spacing: 2px; color: {COLOR_PRIMARY}; font-weight: 700;"
        )
        top.addWidget(title)
        top.addStretch(1)

        done_btn = QPushButton("DONE [ESC]")
        done_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        done_btn.clicked.connect(self.accept)
        top.addWidget(done_btn)
        c_lay.addLayout(top)

        self.matrix_view = BiometricMatrixView()
        self.matrix_view.faces_updated.connect(self.faces_updated.emit)
        c_lay.addWidget(self.matrix_view, stretch=1)
        root.addWidget(canvas)

    def done(self, result: int) -> None:
        self.matrix_view.stop_preview()
        super().done(result)
