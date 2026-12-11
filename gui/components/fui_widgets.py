"""Reusable CyberLife FUI primitives for Project Dhatri.

Provides custom-painted widgets matching the Stitch FUI design system:
- FuiCanvasWidget: #07090D obsidian carbon backdrop + dot-matrix + 96px grid + radial glow
- HudGlassFrame: smoked-glass container with 1px borders and tactical corner L-brackets
- SegmentedMeterWidget: 12/16-segment progress indicator
- CircularGaugeWidget: 56px SVG-style ring gauge (VRAM, TEMP, LOAD)
- SparklineWidget: live rolling polyline sparkline for active subsystems
- AudioWaveformWidget: 12-bar RMS-reactive audio waveform
- MicroBarChartWidget: 8-bar token speed micro-chart
"""

from __future__ import annotations

import math
from collections import deque
from typing import Iterable, Sequence

from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import QBrush, QColor, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient
from PyQt6.QtWidgets import QFrame, QWidget

from gui.styles import COLOR_BG, COLOR_PRIMARY, COLOR_SECONDARY, COLOR_TEXT_MUTED


def paint_fui_background(
    painter: QPainter,
    rect,
    glow_center: tuple[float, float] = (0.50, 0.46),
    glow_color: QColor | None = None,
) -> None:
    """Paint the #07090D obsidian grid, dot-matrix, and volumetric radial glow."""
    w = float(rect.width())
    h = float(rect.height())
    painter.fillRect(rect, QColor(COLOR_BG))

    if w <= 0 or h <= 0:
        return

    # Radial volumetric backlight
    gx = w * glow_center[0]
    gy = h * glow_center[1]
    radius = max(w, h) * 0.46
    base_glow = QColor(glow_color) if glow_color is not None else QColor(56, 189, 248)
    grad = QRadialGradient(QPointF(gx, gy), radius)
    c0 = QColor(base_glow)
    c0.setAlpha(30)
    c1 = QColor(14, 18, 26, 60)
    c2 = QColor(7, 9, 13, 0)
    grad.setColorAt(0.0, c0)
    grad.setColorAt(0.45, c1)
    grad.setColorAt(1.0, c2)
    painter.fillRect(rect, QBrush(grad))

    # 96px architectural hairline grid
    painter.setPen(QPen(QColor(255, 255, 255, 7), 1.0))
    step_grid = 96
    for x in range(0, int(w) + 1, step_grid):
        painter.drawLine(x, 0, x, int(h))
    for y in range(0, int(h) + 1, step_grid):
        painter.drawLine(0, y, int(w), y)

    # 24px micro dot-matrix
    dot_pen = QPen(QColor(255, 255, 255, 11), 1.2)
    painter.setPen(dot_pen)
    step_dot = 24
    points = [
        QPointF(float(x), float(y))
        for y in range(12, int(h), step_dot)
        for x in range(12, int(w), step_dot)
    ]
    if points:
        painter.drawPoints(points)


class FuiCanvasWidget(QWidget):
    """Top-level canvas container painting the CyberLife obsidian dot/grid backdrop."""

    def __init__(self, glow_center: tuple[float, float] = (0.50, 0.46), parent=None) -> None:
        super().__init__(parent)
        self._glow_center = glow_center
        self._glow_color = QColor(COLOR_PRIMARY)

    def set_glow_color(self, color: str | QColor) -> None:
        self._glow_color = QColor(color)
        self.update()

    def set_glow_center(self, cx: float, cy: float) -> None:
        self._glow_center = (cx, cy)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        paint_fui_background(painter, self.rect(), self._glow_center, self._glow_color)
        super().paintEvent(event)


class HudGlassFrame(QFrame):
    """Smoked-glass HUD card with crisp 1px border and tactical L-shaped corner brackets."""

    def __init__(
        self,
        corner_color: str = COLOR_PRIMARY,
        corner_alpha: int = 190,
        corner_size: int = 9,
        top_accent_color: str | None = None,
        bg_alpha: int = 148,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._corner_color = QColor(corner_color)
        self._corner_color.setAlpha(corner_alpha)
        self._corner_size = corner_size
        self._top_accent = QColor(top_accent_color) if top_accent_color else None
        self._bg_alpha = bg_alpha
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

    def set_corner_color(self, color: str, alpha: int = 190) -> None:
        self._corner_color = QColor(color)
        self._corner_color.setAlpha(alpha)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        r = self.rect().adjusted(0, 0, -1, -1)

        # Smoked glass fill
        painter.fillRect(r, QColor(14, 18, 26, self._bg_alpha))

        # Subtle outer 1px border
        painter.setPen(QPen(QColor(255, 255, 255, 20), 1.0))
        painter.drawRect(r)

        # Optional glowing top hairline accent
        if self._top_accent is not None:
            accent = QColor(self._top_accent)
            accent.setAlpha(180)
            painter.setPen(QPen(accent, 1.0))
            painter.drawLine(r.left(), r.top(), r.right(), r.top())

        # Tactical L-shaped corner brackets
        cs = self._corner_size
        painter.setPen(QPen(self._corner_color, 1.25))
        x1, y1, x2, y2 = r.left(), r.top(), r.right(), r.bottom()
        # Top-Left
        painter.drawLine(x1, y1, x1 + cs, y1)
        painter.drawLine(x1, y1, x1, y1 + cs)
        # Top-Right
        painter.drawLine(x2 - cs, y1, x2, y1)
        painter.drawLine(x2, y1, x2, y1 + cs)
        # Bottom-Left
        painter.drawLine(x1, y2 - cs, x1, y2)
        painter.drawLine(x1, y2, x1 + cs, y2)
        # Bottom-Right
        painter.drawLine(x2 - cs, y2, x2, y2)
        painter.drawLine(x2, y2 - cs, x2, y2)


class SegmentedMeterWidget(QWidget):
    """Crisp segmented horizontal telemetry bar (12 or 16 segments)."""

    def __init__(
        self,
        segments: int = 12,
        fill_color: str = COLOR_PRIMARY,
        bar_height: int = 6,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._segments = max(4, int(segments))
        self._fill_color = QColor(fill_color)
        self._ratio = 0.0
        self._bar_height = bar_height
        self.setFixedHeight(max(6, bar_height + 2))

    def set_value(self, ratio: float, fill_color: str | None = None) -> None:
        self._ratio = max(0.0, min(1.0, float(ratio)))
        if fill_color is not None:
            self._fill_color = QColor(fill_color)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        w = float(self.width())
        h = float(self._bar_height)
        y = (self.height() - h) * 0.5
        gap = 3.0 if self._segments <= 12 else 2.0
        seg_w = max(2.0, (w - gap * (self._segments - 1)) / self._segments)
        lit = int(round(self._ratio * self._segments))
        if self._ratio > 0.01 and lit == 0:
            lit = 1

        inactive = QColor(255, 255, 255, 20)
        for i in range(self._segments):
            x = i * (seg_w + gap)
            color = self._fill_color if i < lit else inactive
            painter.fillRect(QRectF(x, y, seg_w, h), color)


class CircularGaugeWidget(QWidget):
    """56px CyberLife circular telemetry gauge with centered monospace reading."""

    def __init__(
        self,
        label: str,
        value_text: str = "0%",
        ratio: float = 0.0,
        ring_color: str = COLOR_SECONDARY,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._label = label
        self._value_text = value_text
        self._ratio = max(0.0, min(1.0, ratio))
        self._ring_color = QColor(ring_color)
        self.setFixedSize(72, 78)

    def set_reading(self, value_text: str, ratio: float, ring_color: str | None = None) -> None:
        self._value_text = value_text
        self._ratio = max(0.0, min(1.0, float(ratio)))
        if ring_color is not None:
            self._ring_color = QColor(ring_color)
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        ring_size = 52.0
        left = (self.width() - ring_size) * 0.5
        top = 2.0
        rect = QRectF(left, top, ring_size, ring_size)

        # Track
        painter.setPen(QPen(QColor(255, 255, 255, 22), 3.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(rect)

        # Progress arc starting at 12 o'clock (90 deg * 16)
        if self._ratio > 0.0:
            pen = QPen(self._ring_color, 3.0)
            pen.setCapStyle(Qt.PenCapStyle.FlatCap)
            painter.setPen(pen)
            span = -int(round(360.0 * 16.0 * self._ratio))
            painter.drawArc(rect, 90 * 16, span)

        # Center reading
        font = painter.font()
        font.setFamily("JetBrains Mono")
        font.setPixelSize(11)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(self._ring_color)
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self._value_text)

        # Bottom label
        font.setPixelSize(10)
        font.setBold(False)
        painter.setFont(font)
        painter.setPen(QColor(COLOR_TEXT_MUTED))
        lbl_rect = QRectF(0, top + ring_size + 3, self.width(), 18)
        painter.drawText(lbl_rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, self._label)


class SparklineWidget(QWidget):
    """Compact live polyline sparkline used in the Active Subsystems rail."""

    def __init__(
        self,
        values: Sequence[float] = (0.2, 0.35, 0.28, 0.65, 0.5, 0.72, 0.45),
        color: str = COLOR_PRIMARY,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._values = deque([float(v) for v in values], maxlen=14)
        self._color = QColor(color)
        self.setFixedSize(62, 18)

    def push_sample(self, value: float, color: str | None = None) -> None:
        self._values.append(max(0.05, min(1.0, float(value))))
        if color is not None:
            self._color = QColor(color)
        self.update()

    def set_color(self, color: str) -> None:
        self._color = QColor(color)
        self.update()

    def paintEvent(self, event) -> None:
        if len(self._values) < 2:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = float(self.width()) - 2.0
        h = float(self.height()) - 4.0
        vals = list(self._values)
        step_x = w / max(1, len(vals) - 1)

        path = QPainterPath()
        for idx, val in enumerate(vals):
            x = 1.0 + idx * step_x
            y = 2.0 + (1.0 - max(0.0, min(1.0, val))) * h
            if idx == 0:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)

        painter.setPen(QPen(self._color, 1.4))
        painter.drawPath(path)


class AudioWaveformWidget(QWidget):
    """12-bar symmetrical live audio waveform visualizer."""

    _BASE_WEIGHTS = (0.32, 0.55, 0.92, 0.50, 0.78, 0.40, 0.96, 0.54, 0.88, 0.45, 0.68, 0.30)

    def __init__(self, bar_count: int = 12, parent=None) -> None:
        super().__init__(parent)
        self._count = bar_count
        self._color = QColor(COLOR_PRIMARY)
        self._rms = 0.0
        self._smoothed_rms = 0.0
        self._active = False
        self._phase = 0.0
        self.setFixedSize(94, 24)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._step)
        self._timer.start(33)  # Smooth 30 FPS

    def set_rms(self, rms: float) -> None:
        self._rms = max(0.0, float(rms))

    def set_state(self, state: str, color: str | None = None) -> None:
        upper = (state or "").upper()
        self._active = upper in ("RECORDING", "SPEAKING", "PROCESSING")
        if color is not None:
            self._color = QColor(color)
        self.update()

    def set_color(self, color: str) -> None:
        self._color = QColor(color)
        self.update()

    def _step(self) -> None:
        self._phase += 0.16 if self._active else 0.06
        target = min(1.0, self._rms / 2400.0)
        if target > self._smoothed_rms:
            self._smoothed_rms += (target - self._smoothed_rms) * 0.45
        else:
            self._smoothed_rms += (target - self._smoothed_rms) * 0.14
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        w = float(self.width())
        h = float(self.height())
        bar_w = 2.5
        gap = (w - self._count * bar_w) / max(1, self._count - 1)

        for i in range(self._count):
            weight = self._BASE_WEIGHTS[i % len(self._BASE_WEIGHTS)]
            osc = 0.5 + 0.5 * math.sin(self._phase + i * 0.75)
            amp = 0.25 + 0.35 * weight + (0.45 * osc * (0.35 + self._smoothed_rms) if self._active else 0.15 * osc)
            amp = max(0.18, min(1.0, amp))
            bar_h = max(4.0, h * amp)
            x = i * (bar_w + gap)
            y = (h - bar_h) * 0.5
            col = QColor(self._color)
            col.setAlpha(int(120 + 135 * amp))
            painter.fillRect(QRectF(x, y, bar_w, bar_h), col)


class MicroBarChartWidget(QWidget):
    """8-bar vertical micro-chart for Diagnostics Cognitive Core token throughput."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._bars = deque([0.42, 0.55, 0.48, 0.72, 0.85, 0.70, 0.96, 0.78], maxlen=8)
        self._color = QColor(COLOR_PRIMARY)
        self.setFixedSize(88, 28)

    def push_bar(self, ratio: float) -> None:
        self._bars.append(max(0.20, min(1.0, float(ratio))))
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        w = float(self.width())
        h = float(self.height())
        n = len(self._bars)
        bar_w = 6.0
        gap = (w - n * bar_w) / max(1, n - 1)
        for i, val in enumerate(self._bars):
            bh = max(4.0, h * val)
            x = i * (bar_w + gap)
            y = h - bh
            col = QColor(self._color)
            col.setAlpha(int(105 + 150 * val))
            painter.fillRect(QRectF(x, y, bar_w, bh), col)
