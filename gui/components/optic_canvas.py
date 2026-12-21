"""Zero-flicker HiDPI vector optic canvas for live playback and HUD annotations."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QImage, QPainter, QPen
from PyQt6.QtWidgets import QSizePolicy, QWidget

from gui.styles import (
    COLOR_BG,
    COLOR_ERROR,
    COLOR_OFFLINE,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_TEXT_PRIMARY,
    FONT_MONO,
    mono_font_name,
)


def compute_fit_rects(
    src_w: int,
    src_h: int,
    dst_w: float,
    dst_h: float,
    fit_mode: str = "contain",
) -> Tuple[QRectF, QRectF]:
    """Return (source_rect, target_rect) preserving aspect ratio for contain or cover."""
    sw = float(max(1, src_w))
    sh = float(max(1, src_h))
    dw = float(max(1.0, dst_w))
    dh = float(max(1.0, dst_h))

    src_ratio = sw / sh
    dst_ratio = dw / dh
    if str(fit_mode or "contain").lower() == "cover":
        if src_ratio > dst_ratio:
            crop_w = sh * dst_ratio
            sx = (sw - crop_w) * 0.5
            return QRectF(sx, 0.0, crop_w, sh), QRectF(0.0, 0.0, dw, dh)
        crop_h = sw / dst_ratio
        sy = (sh - crop_h) * 0.5
        return QRectF(0.0, sy, sw, crop_h), QRectF(0.0, 0.0, dw, dh)

    if src_ratio > dst_ratio:
        tw = dw
        th = dw / src_ratio
        return QRectF(0.0, 0.0, sw, sh), QRectF(0.0, (dh - th) * 0.5, tw, th)
    th = dh
    tw = dh * src_ratio
    return QRectF(0.0, 0.0, sw, sh), QRectF((dw - tw) * 0.5, 0.0, tw, th)


def _kind_accent(kind: str, fallback_bgr: Sequence[int]) -> QColor:
    if kind == "known":
        return QColor("#22D3EE")  # Crisp CyberLife cyan
    if kind == "unknown":
        return QColor("#F87171")  # Alert coral-red
    if kind == "spoof":
        return QColor("#F59E0B")  # Warning amber
    if len(fallback_bgr) == 3:
        b, g, r = (int(v) for v in fallback_bgr)
        return QColor(r, g, b)
    return QColor(COLOR_PRIMARY)


class OpticCanvasWidget(QWidget):
    """Paints raw BGR frames directly via QPainter + crisp vector boxes & dual FPS badge."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._frame_ref: Optional[np.ndarray] = None
        self._qimage: Optional[QImage] = None
        self._annotations: List[Dict[str, Any]] = []
        self._placeholder_text = "OPTIC FEED OFFLINE"
        self._fps_text = "OFFLINE"
        self._ai_hz_text = ""
        self._badge_text = "STANDBY"
        self._is_live = False
        self._accent_color = COLOR_OFFLINE
        self._mirror = True
        self._fit_mode = "contain"
        self._overlay_style = "hud"

        self.setMinimumHeight(200)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setStyleSheet(
            f"background-color: {COLOR_BG}; color: {COLOR_OFFLINE}; "
            f"font-family: {FONT_MONO}; font-size: 11px; letter-spacing: 1px; border: none;"
        )

    def set_display_options(
        self,
        *,
        mirror: Optional[bool] = None,
        fit_mode: Optional[str] = None,
        overlay_style: Optional[str] = None,
    ) -> None:
        if mirror is not None:
            self._mirror = bool(mirror)
        if fit_mode is not None:
            self._fit_mode = str(fit_mode).strip().lower()
        if overlay_style is not None:
            self._overlay_style = str(overlay_style).strip().lower()
        self.update()

    def setText(self, text: str) -> None:
        """QLabel-compatible placeholder text setter."""
        self._placeholder_text = str(text or "")
        self.update()

    def clear(self) -> None:
        """Drop active frame and return to placeholder canvas."""
        self._frame_ref = None
        self._qimage = None
        self._annotations = []
        self.update()

    def set_frame_packet(self, frame_bgr: np.ndarray, annotations: List[Dict[str, Any]]) -> None:
        """Bind backing NumPy frame directly to QImage(Format_BGR888) without copying."""
        if frame_bgr is None or frame_bgr.size == 0:
            return
        if not frame_bgr.flags["C_CONTIGUOUS"]:
            frame_bgr = np.ascontiguousarray(frame_bgr)
        h, w, ch = frame_bgr.shape
        if ch != 3:
            return
        self._frame_ref = frame_bgr
        self._qimage = QImage(frame_bgr.data, w, h, ch * w, QImage.Format.Format_BGR888)
        self._annotations = annotations
        self.update()

    def set_qimage(self, qimg: QImage, annotations: Optional[List[Dict[str, Any]]] = None) -> None:
        """Legacy QImage path (no extra QPixmap scaling)."""
        self._frame_ref = None
        self._qimage = qimg
        self._annotations = list(annotations) if annotations is not None else []
        self.update()

    def set_telemetry(
        self,
        fps_text: str,
        is_live: bool,
        *,
        badge_text: Optional[str] = None,
        accent_color: Optional[str] = None,
        ai_hz_text: Optional[str] = None,
    ) -> None:
        self._fps_text = fps_text
        self._is_live = bool(is_live)
        self._badge_text = badge_text if badge_text is not None else ("REC" if self._is_live else "STANDBY")
        self._accent_color = accent_color if accent_color is not None else (COLOR_PRIMARY if self._is_live else COLOR_OFFLINE)
        if ai_hz_text is not None:
            self._ai_hz_text = ai_hz_text
        elif not self._is_live:
            self._ai_hz_text = ""
        self.update()

    def _map_box_to_widget(
        self,
        box: Sequence[float],
        src_rect: QRectF,
        dst_rect: QRectF,
    ) -> Optional[QRectF]:
        x1, y1, x2, y2 = (float(v) for v in box[:4])
        if self._mirror:
            full_w = float(self._qimage.width()) if self._qimage is not None else src_rect.width()
            x1, x2 = full_w - x2, full_w - x1
        sx = dst_rect.width() / max(1.0, src_rect.width())
        sy = dst_rect.height() / max(1.0, src_rect.height())
        wx1 = dst_rect.left() + (x1 - src_rect.left()) * sx
        wy1 = dst_rect.top() + (y1 - src_rect.top()) * sy
        wx2 = dst_rect.left() + (x2 - src_rect.left()) * sx
        wy2 = dst_rect.top() + (y2 - src_rect.top()) * sy
        clamped = QRectF(wx1, wy1, max(4.0, wx2 - wx1), max(4.0, wy2 - wy1)).intersected(dst_rect)
        return clamped if clamped.width() >= 6.0 and clamped.height() >= 6.0 else None

    def _draw_vector_annotations(
        self, painter: QPainter, src_rect: QRectF, dst_rect: QRectF
    ) -> None:
        if self._overlay_style == "clean" or not self._annotations:
            return
        font = painter.font()
        font.setFamily(mono_font_name())
        font.setPixelSize(10 if self.width() < 520 else 11)
        font.setBold(True)
        painter.setFont(font)
        fm = painter.fontMetrics()

        for ann in self._annotations:
            rect = self._map_box_to_widget(ann["box"], src_rect, dst_rect)
            if rect is None:
                continue
            kind = str(ann.get("kind", "object"))
            accent = _kind_accent(kind, ann.get("color", (255, 150, 0)))
            x1, y1, x2, y2 = rect.left(), rect.top(), rect.right(), rect.bottom()
            arm = min(14.0, max(6.0, min(rect.width(), rect.height()) * 0.22))

            if self._overlay_style == "hud":
                subtle = QColor(accent)
                subtle.setAlpha(105)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(subtle, 1.0))
                painter.drawRect(rect)

            painter.setPen(QPen(accent, 2.0))
            painter.drawLine(QPointF(x1, y1), QPointF(x1 + arm, y1))
            painter.drawLine(QPointF(x1, y1), QPointF(x1, y1 + arm))
            painter.drawLine(QPointF(x2 - arm, y1), QPointF(x2, y1))
            painter.drawLine(QPointF(x2, y1), QPointF(x2, y1 + arm))
            painter.drawLine(QPointF(x1, y2 - arm), QPointF(x1, y2))
            painter.drawLine(QPointF(x1, y2), QPointF(x1 + arm, y2))
            painter.drawLine(QPointF(x2 - arm, y2), QPointF(x2, y2))
            painter.drawLine(QPointF(x2, y2 - arm), QPointF(x2, y2))

            label = str(ann.get("label", ""))
            if not label:
                continue
            tw = float(fm.horizontalAdvance(label)) + 12.0
            th = float(fm.height()) + 5.0
            px = min(max(dst_rect.left() + 2.0, x1), max(dst_rect.left() + 2.0, dst_rect.right() - tw - 2.0))
            py = y1 - th - 2.0 if (y1 - th - 2.0) >= dst_rect.top() + 2.0 else y1 + 2.0
            pill = QRectF(px, py, tw, th)
            painter.setPen(QPen(accent, 0.9))
            painter.setBrush(QColor(7, 9, 13, 215))
            painter.drawRoundedRect(pill, 2.0, 2.0)
            painter.setPen(QColor("#F8FAFC"))
            painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, label)

    def _draw_chrome(self, painter: QPainter) -> None:
        w = float(self.width())
        h = float(self.height())
        m = 10.0
        arm = 12.0
        crop_col = QColor(255, 255, 255, 190) if self._is_live else QColor(148, 163, 184, 90)
        painter.setPen(QPen(crop_col, 1.1))
        painter.drawLine(QPointF(m, m), QPointF(m + arm, m))
        painter.drawLine(QPointF(m, m), QPointF(m, m + arm))
        painter.drawLine(QPointF(w - m - arm, m), QPointF(w - m, m))
        painter.drawLine(QPointF(w - m, m), QPointF(w - m, m + arm))
        painter.drawLine(QPointF(m, h - m - arm), QPointF(m, h - m))
        painter.drawLine(QPointF(m, h - m), QPointF(m + arm, h - m))
        painter.drawLine(QPointF(w - m - arm, h - m), QPointF(w - m, h - m))
        painter.drawLine(QPointF(w - m, h - m - arm), QPointF(w - m, h - m))

        font = painter.font()
        font.setFamily(mono_font_name())
        font.setPixelSize(10)
        font.setBold(True)
        painter.setFont(font)

        # Top-Left status pill
        pill_w = 74.0 if len(self._badge_text) > 4 else 56.0
        rec_rect = QRectF(18.0, 16.0, pill_w, 20.0)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(7, 9, 13, 205))
        painter.drawRoundedRect(rec_rect, 3.0, 3.0)
        painter.setBrush(QColor(COLOR_ERROR if self._is_live else self._accent_color))
        painter.drawEllipse(QRectF(25.0, 23.0, 6.0, 6.0))
        painter.setPen(QColor(COLOR_TEXT_PRIMARY if self._is_live else self._accent_color))
        painter.drawText(QRectF(35.0, 16.0, pill_w - 20.0, 20.0), Qt.AlignmentFlag.AlignVCenter, self._badge_text)

        # Top-Right dual FPS badge (honest playback FPS + subtle AI Hz tag)
        badge_txt = f"{self._fps_text} · {self._ai_hz_text}" if (self._is_live and self._ai_hz_text) else self._fps_text
        bw = max(64.0, float(painter.fontMetrics().horizontalAdvance(badge_txt)) + 16.0)
        fps_rect = QRectF(w - bw - 18.0, 16.0, bw, 20.0)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(7, 9, 13, 205))
        painter.drawRoundedRect(fps_rect, 3.0, 3.0)
        painter.setPen(QColor(self._accent_color))
        painter.drawText(fps_rect, Qt.AlignmentFlag.AlignCenter, badge_txt)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(COLOR_BG))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        if self._qimage is not None and not self._qimage.isNull():
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            src_rect, dst_rect = compute_fit_rects(
                self._qimage.width(),
                self._qimage.height(),
                float(self.width()),
                float(self.height()),
                self._fit_mode,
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
            self._draw_vector_annotations(painter, src_rect, dst_rect)
        else:
            font = painter.font()
            font.setFamily(mono_font_name())
            font.setPixelSize(11)
            painter.setFont(font)
            painter.setPen(QColor(COLOR_OFFLINE))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._placeholder_text)

        self._draw_chrome(painter)
