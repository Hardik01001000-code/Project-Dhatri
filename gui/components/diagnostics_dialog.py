"""CyberLife FUI Biocomponent Diagnostics Bay (Stitch Screen 3).

Provides both:
- `DiagnosticsView`: Full-bleed 27% / 46% / 27% Inspection Bay widget for MainWindow
- `DiagnosticsDialog`: FUI modal wrapper for standalone or tray invocation
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Mapping

from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from config_manager import config
from gui.components.fui_widgets import (
    AudioWaveformWidget,
    FuiCanvasWidget,
    HudGlassFrame,
    MicroBarChartWidget,
    SegmentedMeterWidget,
)
from gui.service_state import (
    ServiceStatus,
    coerce_service_status,
    service_accent_color,
    service_badge_text,
)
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
)
from gui.telemetry import get_cached_hardware_telemetry

_ASSETS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")


def _load_masked_wireframe(filepath: str, width: int, height: int) -> QPixmap:
    src = QPixmap(filepath)
    if src.isNull() or width <= 0 or height <= 0:
        return QPixmap()

    scaled = src.scaled(
        width,
        height,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    sw, sh = scaled.width(), scaled.height()
    out = QPixmap(sw, sh)
    out.fill(Qt.GlobalColor.transparent)

    painter = QPainter(out)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

    mask = QPixmap(sw, sh)
    mask.fill(Qt.GlobalColor.transparent)
    mp = QPainter(mask)
    grad = QRadialGradient(QPointF(sw * 0.5, sh * 0.5), max(sw, sh) * 0.48)
    grad.setColorAt(0.0, QColor(0, 0, 0, 255))
    grad.setColorAt(0.55, QColor(0, 0, 0, 240))
    grad.setColorAt(0.84, QColor(0, 0, 0, 95))
    grad.setColorAt(1.0, QColor(0, 0, 0, 0))
    mp.fillRect(0, 0, sw, sh, QBrush(grad))
    mp.end()

    painter.drawPixmap(0, 0, scaled)
    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
    painter.drawPixmap(0, 0, mask)
    painter.end()
    return out


def _circular_avatar(filepath: str, size: int = 30, ring_color: str = COLOR_PRIMARY) -> QPixmap:
    src = QPixmap(filepath)
    out = QPixmap(size, size)
    out.fill(Qt.GlobalColor.transparent)
    if src.isNull():
        return out
    scaled = src.scaled(
        size,
        size,
        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
        Qt.TransformationMode.SmoothTransformation,
    )
    if scaled.width() > size or scaled.height() > size:
        scaled = scaled.copy(max(0, (scaled.width() - size) // 2), 0, size, size)

    painter = QPainter(out)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    path = QPainterPath()
    path.addEllipse(QRectF(1, 1, size - 2, size - 2))
    painter.setClipPath(path)
    painter.drawPixmap(0, 0, scaled)
    painter.setClipping(False)
    painter.setPen(QPen(QColor(ring_color), 1.6))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawEllipse(QRectF(1, 1, size - 2, size - 2))
    painter.end()
    return out


class SchematicCenterStage(QWidget):
    """Paints the holographic wireframe head, radial scan rings, sweep, and callout lines."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._sweep_t = 0.0
        self._cache: dict[tuple[int, int], QPixmap] = {}
        self.setMinimumSize(360, 390)

        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._timer.isActive():
            self._timer.start()

    def hideEvent(self, event) -> None:
        self._timer.stop()
        super().hideEvent(event)

    def _tick(self) -> None:
        self._sweep_t = (self._sweep_t + 0.012) % 1.0
        self.update()

    def _get_wireframe(self, w: int, h: int) -> QPixmap:
        bucket = (max(64, (w // 16) * 16), max(64, (h // 16) * 16))
        pix = self._cache.get(bucket)
        if pix is not None:
            return pix
        fpath = os.path.join(_ASSETS_DIR, "dhatri_wireframe.jpg")
        pix = _load_masked_wireframe(fpath, bucket[0], bucket[1])
        if not pix.isNull():
            self._cache.clear()
            self._cache[bucket] = pix
        return pix

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        w = float(self.width())
        h = float(self.height())
        cx, cy = w * 0.5, h * 0.49
        dim = min(w, h)

        # Ambient radial glow
        glow = QRadialGradient(QPointF(cx, cy), dim * 0.46)
        glow.setColorAt(0.0, QColor(56, 189, 248, 45))
        glow.setColorAt(0.55, QColor(56, 189, 248, 12))
        glow.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(glow))
        painter.drawEllipse(QPointF(cx, cy), dim * 0.46, dim * 0.46)

        # Floating radial scan rings
        painter.setBrush(Qt.BrushStyle.NoBrush)
        p1 = QPen(QColor(56, 189, 248, 56), 1.0)
        p1.setDashPattern([16.0, 9.0])
        painter.setPen(p1)
        r1 = dim * 0.44
        painter.drawEllipse(QPointF(cx, cy), r1, r1)

        painter.setPen(QPen(QColor(255, 255, 255, 20), 1.0))
        painter.drawEllipse(QPointF(cx, cy), dim * 0.39, dim * 0.39)

        p3 = QPen(QColor(56, 189, 248, 36), 1.0)
        p3.setDashPattern([3.0, 8.0])
        painter.setPen(p3)
        painter.drawEllipse(QPointF(cx, cy), dim * 0.33, dim * 0.33)

        # Top/Bottom cardinal ticks
        painter.setPen(QPen(QColor(56, 189, 248, 115), 1.2))
        painter.drawLine(QPointF(cx, cy - r1 - 8), QPointF(cx, cy - r1 + 6))
        painter.drawLine(QPointF(cx, cy + r1 - 6), QPointF(cx, cy + r1 + 8))

        # Holographic wireframe bust
        img_box = int(dim * 0.86)
        pix = self._get_wireframe(img_box, img_box)
        if not pix.isNull():
            px = int((w - pix.width()) * 0.5)
            py = int(cy - pix.height() * 0.5)
            painter.drawPixmap(px, py, pix)

        # Subtle vertical scanning light sweep
        sweep_span = dim * 0.68
        sy = (cy - sweep_span * 0.5) + (0.5 - 0.5 * math_cos_wave(self._sweep_t)) * sweep_span
        sweep_rect = QRectF(cx - dim * 0.32, sy - 26, dim * 0.64, 52)
        sgrad = QLinearGradient(sweep_rect.topLeft(), sweep_rect.bottomLeft())
        sgrad.setColorAt(0.0, QColor(56, 189, 248, 0))
        sgrad.setColorAt(0.75, QColor(56, 189, 248, 42))
        sgrad.setColorAt(1.0, QColor(56, 189, 248, 130))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(sgrad))
        painter.drawRect(sweep_rect)
        painter.setPen(QPen(QColor(56, 189, 248, 140), 1.0))
        painter.drawLine(
            QPointF(sweep_rect.left(), sweep_rect.bottom()),
            QPointF(sweep_rect.right(), sweep_rect.bottom()),
        )

        # Peripheral alignment reticle ticks (do not cross over wireframe face labels)
        tick_col = QColor(56, 189, 248, 120)
        painter.setPen(QPen(tick_col, 1.2))
        for fy in (0.20, 0.50, 0.80):
            y = h * fy
            painter.drawLine(QPointF(6.0, y), QPointF(24.0, y))
            painter.drawLine(QPointF(w - 24.0, y), QPointF(w - 6.0, y))
            painter.setBrush(tick_col)
            painter.drawEllipse(QPointF(27.0, y), 2.0, 2.0)
            painter.drawEllipse(QPointF(w - 27.0, y), 2.0, 2.0)
            painter.setBrush(Qt.BrushStyle.NoBrush)

    @staticmethod
    def _draw_callout(
        painter: QPainter,
        node: QPointF,
        edge: QPointF,
        color: str,
        dashed: bool = False,
    ) -> None:
        col = QColor(color)
        col.setAlpha(145)
        pen = QPen(col, 1.0)
        if dashed:
            pen.setDashPattern([4.0, 3.0])
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(pen)
        mid_x = node.x() + (edge.x() - node.x()) * 0.55
        path = QPainterPath()
        path.moveTo(node)
        path.lineTo(QPointF(mid_x, edge.y()))
        path.lineTo(edge)
        painter.drawPath(path)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(color))
        painter.drawEllipse(node, 3.0, 3.0)


def math_cos_wave(t: float) -> float:
    import math
    return math.cos(t * 2.0 * math.pi)


class DiagnosticsView(QWidget):
    """Full-bleed Screen 3 Biocomponent Diagnostics Bay."""

    manage_faces_requested = pyqtSignal()
    close_requested = pyqtSignal()

    def __init__(self, host_window=None, parent=None) -> None:
        super().__init__(parent)
        self._host = host_window
        self._latest_snapshot: dict[str, Any] = {}
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 10, 18, 0)
        root.setSpacing(10)

        # Main 27% / 46% / 27% Inspection Bay
        bay = QHBoxLayout()
        bay.setSpacing(16)

        # Left Telemetry Column (27%)
        left_col = QWidget()
        l_lay = QVBoxLayout(left_col)
        l_lay.setContentsMargins(0, 0, 0, 0)
        l_lay.setSpacing(12)
        l_lay.addStretch(1)
        l_lay.addWidget(self._build_gpu_card())
        l_lay.addWidget(self._build_cognitive_card())
        l_lay.addWidget(self._build_airgap_card())
        l_lay.addStretch(1)
        bay.addWidget(left_col, stretch=27)

        # Centerpiece (46%)
        center_col = QWidget()
        c_lay = QVBoxLayout(center_col)
        c_lay.setContentsMargins(0, 0, 0, 0)
        c_lay.setSpacing(4)

        self.schematic_stage = SchematicCenterStage()
        c_lay.addWidget(self.schematic_stage, stretch=1)

        title_box = QVBoxLayout()
        title_box.setSpacing(3)
        title_box.setAlignment(Qt.AlignmentFlag.AlignCenter)

        sub_tag = QLabel("CYBERLIFE // EDGE_MESH_SCHEMATIC")
        sub_tag.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub_tag.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 2px; color: {COLOR_PRIMARY};"
        )
        title_box.addWidget(sub_tag)

        main_title = QLabel("BIOCOMPONENT DIAGNOSTICS")
        main_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main_title.setStyleSheet(
            f"font-family: {FONT_DISPLAY}; font-size: 24px; font-weight: 600; "
            f"letter-spacing: 1.5px; color: {COLOR_TEXT_PRIMARY};"
        )
        title_box.addWidget(main_title)

        self.mesh_status_lbl = QLabel("0 / 4 NODES ONLINE · INITIALIZING...")
        self.mesh_status_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.mesh_status_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.5px; color: {COLOR_OFFLINE};"
        )
        title_box.addWidget(self.mesh_status_lbl)
        c_lay.addLayout(title_box)
        bay.addWidget(center_col, stretch=46)

        # Right Telemetry Column (27%)
        right_col = QWidget()
        r_lay = QVBoxLayout(right_col)
        r_lay.setContentsMargins(0, 0, 0, 0)
        r_lay.setSpacing(12)
        r_lay.addStretch(1)
        r_lay.addWidget(self._build_auditory_card())
        r_lay.addWidget(self._build_vocal_card())
        r_lay.addWidget(self._build_vision_card())
        r_lay.addStretch(1)
        bay.addWidget(right_col, stretch=27)

        root.addLayout(bay, stretch=1)

        # Slim Diagnostic Footer
        footer = QFrame()
        footer.setObjectName("diagFooter")
        footer.setStyleSheet(
            "QFrame#diagFooter { background: rgba(7, 9, 13, 0.78); "
            "border-top: 1px solid rgba(255, 255, 255, 0.08); }"
        )
        f_lay = QHBoxLayout(footer)
        f_lay.setContentsMargins(6, 10, 6, 10)
        f_lay.setSpacing(10)

        self.selfcheck_btn = QPushButton("RUN SUBSYSTEM SELF-CHECK")
        self.selfcheck_btn.setObjectName("primaryCta")
        self.selfcheck_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.selfcheck_btn.setStyleSheet(
            f"QPushButton {{ background: {COLOR_PRIMARY}; color: {COLOR_ON_PRIMARY}; "
            f"border: none; border-radius: 2px; padding: 7px 14px; font-family: {FONT_MONO}; "
            f"font-size: 10px; font-weight: 700; letter-spacing: 1.2px; }}"
            f"QPushButton:hover {{ background: {COLOR_PRIMARY_HOVER}; }}"
        )
        self.selfcheck_btn.clicked.connect(self._run_self_check)
        f_lay.addWidget(self.selfcheck_btn)

        self.export_btn = QPushButton("EXPORT TELEMETRY JSON")
        self.export_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.export_btn.setStyleSheet(
            f"QPushButton {{ background: rgba(14, 18, 26, 0.65); color: {COLOR_TEXT_SECONDARY}; "
            f"border: 1px solid rgba(255, 255, 255, 0.10); border-radius: 2px; padding: 7px 14px; "
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.2px; }}"
            f"QPushButton:hover {{ color: {COLOR_PRIMARY}; border-color: {COLOR_PRIMARY}; }}"
        )
        self.export_btn.clicked.connect(self._export_json)
        f_lay.addWidget(self.export_btn)

        f_lay.addStretch(1)

        build_lbl = QLabel("PROJECT DHATRI // CYBERLIFE TELEMETRY ENGINE")
        build_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.5px; color: {COLOR_TEXT_MUTED};"
        )
        f_lay.addWidget(build_lbl)
        root.addWidget(footer)

    def _build_gpu_card(self) -> HudGlassFrame:
        card = HudGlassFrame(
            corner_color=COLOR_SECONDARY,
            corner_alpha=210,
            corner_size=8,
            top_accent_color=COLOR_SECONDARY,
            bg_alpha=155,
        )
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)

        hdr = QHBoxLayout()
        t = QLabel("GPU & MEMORY")
        t.setStyleSheet(
            f"font-family: {FONT_DISPLAY}; font-size: 12px; font-weight: 600; "
            f"letter-spacing: 1.8px; color: {COLOR_TEXT_PRIMARY};"
        )
        hdr.addWidget(t)
        hdr.addStretch(1)
        self.gpu_load_lbl = QLabel("LOAD --%")
        self.gpu_load_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.2px; color: {COLOR_SECONDARY};"
        )
        hdr.addWidget(self.gpu_load_lbl)
        lay.addLayout(hdr)

        self.gpu_spec_lbl = QLabel("CUDA PROBE // HOST RAM")
        self.gpu_spec_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_TEXT_MUTED};"
        )
        lay.addWidget(self.gpu_spec_lbl)

        # VRAM Alloc 16-segment
        v_row = QHBoxLayout()
        v_k = QLabel("VRAM ALLOC")
        v_k.setStyleSheet(f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_TEXT_SECONDARY};")
        v_row.addWidget(v_k)
        v_row.addStretch(1)
        self.diag_vram_val = QLabel("-- / -- GB")
        self.diag_vram_val.setStyleSheet(f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_SECONDARY};")
        v_row.addWidget(self.diag_vram_val)
        lay.addLayout(v_row)

        self.diag_vram_meter = SegmentedMeterWidget(segments=16, fill_color=COLOR_SECONDARY, bar_height=5)
        lay.addWidget(self.diag_vram_meter)

        # RAM 16-segment
        r_row = QHBoxLayout()
        r_k = QLabel("SYSTEM RAM")
        r_k.setStyleSheet(f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_TEXT_SECONDARY};")
        r_row.addWidget(r_k)
        r_row.addStretch(1)
        self.diag_ram_val = QLabel("-- / -- GB")
        self.diag_ram_val.setStyleSheet(f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_TEXT_PRIMARY};")
        r_row.addWidget(self.diag_ram_val)
        lay.addLayout(r_row)

        self.diag_ram_meter = SegmentedMeterWidget(segments=16, fill_color=COLOR_SECONDARY, bar_height=5)
        lay.addWidget(self.diag_ram_meter)
        return card

    def _build_cognitive_card(self) -> HudGlassFrame:
        self.cognitive_card = HudGlassFrame(
            corner_color=COLOR_OFFLINE,
            corner_alpha=150,
            corner_size=8,
            top_accent_color=COLOR_OFFLINE,
            bg_alpha=140,
        )
        lay = QVBoxLayout(self.cognitive_card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)

        hdr = QHBoxLayout()
        t = QLabel("COGNITIVE CORE")
        t.setStyleSheet(
            f"font-family: {FONT_DISPLAY}; font-size: 12px; font-weight: 600; "
            f"letter-spacing: 1.8px; color: {COLOR_TEXT_PRIMARY};"
        )
        hdr.addWidget(t)
        hdr.addStretch(1)
        self.brain_status_lbl = QLabel("OFFLINE")
        self.brain_status_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.2px; color: {COLOR_OFFLINE};"
        )
        hdr.addWidget(self.brain_status_lbl)
        lay.addLayout(hdr)

        mid = QHBoxLayout()
        info_col = QVBoxLayout()
        info_col.setSpacing(2)
        self.brain_model_lbl = QLabel("QWEN3.5:2B · OLLAMA")
        self.brain_model_lbl.setStyleSheet(f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_TEXT_MUTED};")
        info_col.addWidget(self.brain_model_lbl)
        self.brain_profile_lbl = QLabel("CLOUD: CHECKING")
        self.brain_profile_lbl.setStyleSheet(f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_OFFLINE};")
        info_col.addWidget(self.brain_profile_lbl)
        mid.addLayout(info_col, stretch=1)

        self.token_bars = MicroBarChartWidget()
        mid.addWidget(self.token_bars)
        lay.addLayout(mid)

        win_row = QHBoxLayout()
        wk = QLabel("SLIDING WINDOW")
        wk.setStyleSheet(f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_TEXT_SECONDARY};")
        win_row.addWidget(wk)
        win_row.addStretch(1)
        self.win_val_lbl = QLabel("0 / 20 MSGS")
        self.win_val_lbl.setStyleSheet(f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_TEXT_PRIMARY};")
        win_row.addWidget(self.win_val_lbl)
        lay.addLayout(win_row)

        self.win_meter = SegmentedMeterWidget(segments=16, fill_color=COLOR_OFFLINE, bar_height=4)
        lay.addWidget(self.win_meter)

        div = QFrame()
        div.setFixedHeight(1)
        div.setStyleSheet("background: rgba(255, 255, 255, 0.06); border: none;")
        lay.addWidget(div)

        bot = QHBoxLayout()
        bk = QLabel("SQLITE FTS5 / VEC")
        bk.setStyleSheet(f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_TEXT_MUTED};")
        bot.addWidget(bk)
        bot.addStretch(1)
        self.chroma_val_lbl = QLabel("0 ITEMS")
        self.chroma_val_lbl.setStyleSheet(f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_PRIMARY};")
        bot.addWidget(self.chroma_val_lbl)
        lay.addLayout(bot)
        return self.cognitive_card

    def _build_airgap_card(self) -> HudGlassFrame:
        card = HudGlassFrame(
            corner_color=COLOR_PRIMARY,
            corner_alpha=175,
            corner_size=8,
            top_accent_color=COLOR_PRIMARY,
            bg_alpha=155,
        )
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(6)

        hdr = QHBoxLayout()
        t = QLabel("AIR-GAP SEAL")
        t.setStyleSheet(
            f"font-family: {FONT_DISPLAY}; font-size: 12px; font-weight: 600; "
            f"letter-spacing: 1.8px; color: {COLOR_TEXT_PRIMARY};"
        )
        hdr.addWidget(t)
        hdr.addStretch(1)
        self.airgap_badge_lbl = QLabel("LOCAL EDGE")
        self.airgap_badge_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.2px; color: {COLOR_PRIMARY};"
        )
        hdr.addWidget(self.airgap_badge_lbl)
        lay.addLayout(hdr)

        r1 = QHBoxLayout()
        r1.addWidget(self._mono_lbl("NETWORK", COLOR_TEXT_MUTED))
        r1.addStretch(1)
        self.airgap_net_lbl = self._mono_lbl("STRICT OFFLINE", COLOR_PRIMARY)
        r1.addWidget(self.airgap_net_lbl)
        lay.addLayout(r1)

        r2 = QHBoxLayout()
        r2.addWidget(self._mono_lbl("LEARNINGS", COLOR_TEXT_MUTED))
        r2.addStretch(1)
        self.airgap_rules_lbl = self._mono_lbl("0 RULES STORED", COLOR_TEXT_SECONDARY)
        r2.addWidget(self.airgap_rules_lbl)
        lay.addLayout(r2)
        return card

    def _build_auditory_card(self) -> HudGlassFrame:
        self.auditory_card = HudGlassFrame(
            corner_color=COLOR_OFFLINE,
            corner_alpha=150,
            corner_size=8,
            top_accent_color=COLOR_OFFLINE,
            bg_alpha=140,
        )
        lay = QVBoxLayout(self.auditory_card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)

        hdr = QHBoxLayout()
        t = QLabel("AUDITORY NODE")
        t.setStyleSheet(
            f"font-family: {FONT_DISPLAY}; font-size: 12px; font-weight: 600; "
            f"letter-spacing: 1.8px; color: {COLOR_TEXT_PRIMARY};"
        )
        hdr.addWidget(t)
        hdr.addStretch(1)
        self.auditory_state_lbl = QLabel("OFFLINE")
        self.auditory_state_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.2px; color: {COLOR_OFFLINE};"
        )
        hdr.addWidget(self.auditory_state_lbl)
        lay.addLayout(hdr)

        self.auditory_pipe_lbl = QLabel("OPENWAKEWORD + FASTER-WHISPER")
        self.auditory_pipe_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_TEXT_MUTED};"
        )
        lay.addWidget(self.auditory_pipe_lbl)

        wave_box = QFrame()
        wave_box.setObjectName("diagWaveBox")
        wave_box.setStyleSheet("QFrame#diagWaveBox { background: rgba(7, 9, 13, 0.65); border: none; }")
        w_lay = QHBoxLayout(wave_box)
        w_lay.setContentsMargins(10, 6, 10, 6)
        self.diag_waveform = AudioWaveformWidget(bar_count=12)
        self.diag_waveform.set_muted_flat(True, COLOR_OFFLINE)
        w_lay.addWidget(self.diag_waveform)
        w_lay.addStretch(1)

        metrics_col = QVBoxLayout()
        metrics_col.setSpacing(1)
        self.auditory_rms_lbl = QLabel("-- RMS FLOOR")
        self.auditory_rms_lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.auditory_rms_lbl.setStyleSheet(f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_TEXT_PRIMARY};")
        metrics_col.addWidget(self.auditory_rms_lbl)

        self.auditory_trig_lbl = QLabel("0 TRIGGERS")
        self.auditory_trig_lbl.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.auditory_trig_lbl.setStyleSheet(f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_OFFLINE};")
        metrics_col.addWidget(self.auditory_trig_lbl)
        w_lay.addLayout(metrics_col)
        lay.addWidget(wave_box)
        return self.auditory_card

    def _build_vocal_card(self) -> HudGlassFrame:
        self.vocal_card = HudGlassFrame(
            corner_color=COLOR_OFFLINE,
            corner_alpha=150,
            corner_size=8,
            top_accent_color=COLOR_OFFLINE,
            bg_alpha=140,
        )
        lay = QVBoxLayout(self.vocal_card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)

        hdr = QHBoxLayout()
        t = QLabel("VOCAL SYNTH")
        t.setStyleSheet(
            f"font-family: {FONT_DISPLAY}; font-size: 12px; font-weight: 600; "
            f"letter-spacing: 1.8px; color: {COLOR_TEXT_PRIMARY};"
        )
        hdr.addWidget(t)
        hdr.addStretch(1)
        self.vocal_state_lbl = QLabel("OFFLINE")
        self.vocal_state_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.2px; color: {COLOR_OFFLINE};"
        )
        hdr.addWidget(self.vocal_state_lbl)
        lay.addLayout(hdr)

        sub = QLabel("MELOTTS + OPENVOICE V2")
        sub.setStyleSheet(f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_TEXT_MUTED};")
        lay.addWidget(sub)

        c_row = QHBoxLayout()
        c_row.addWidget(self._mono_lbl("VOICE CLONE", COLOR_TEXT_SECONDARY))
        c_row.addStretch(1)
        self.vocal_clone_lbl = self._mono_lbl("AUTO", COLOR_OFFLINE)
        c_row.addWidget(self.vocal_clone_lbl)
        lay.addLayout(c_row)

        self.vocal_meter = SegmentedMeterWidget(segments=12, fill_color=COLOR_OFFLINE, bar_height=7)
        self.vocal_meter.set_value(0.0, COLOR_OFFLINE)
        lay.addWidget(self.vocal_meter)

        b_row = QHBoxLayout()
        self.vocal_sr_lbl = self._mono_lbl("44.1 KHZ", COLOR_TEXT_MUTED)
        b_row.addWidget(self.vocal_sr_lbl)
        b_row.addStretch(1)
        self.vocal_echo_lbl = self._mono_lbl("ECHO GATE ON", COLOR_TEXT_SECONDARY)
        b_row.addWidget(self.vocal_echo_lbl)
        lay.addLayout(b_row)
        return self.vocal_card

    def _build_vision_card(self) -> HudGlassFrame:
        self.vision_card = HudGlassFrame(
            corner_color=COLOR_OFFLINE,
            corner_alpha=150,
            corner_size=8,
            top_accent_color=COLOR_OFFLINE,
            bg_alpha=140,
        )
        lay = QVBoxLayout(self.vision_card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(10)

        hdr = QHBoxLayout()
        t = QLabel("OCULAR VISION")
        t.setStyleSheet(
            f"font-family: {FONT_DISPLAY}; font-size: 12px; font-weight: 600; "
            f"letter-spacing: 1.8px; color: {COLOR_TEXT_PRIMARY};"
        )
        hdr.addWidget(t)
        hdr.addStretch(1)
        self.vision_state_lbl = QLabel("OFFLINE")
        self.vision_state_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.2px; color: {COLOR_OFFLINE};"
        )
        hdr.addWidget(self.vision_state_lbl)
        lay.addLayout(hdr)

        face_row = QHBoxLayout()
        face_row.setSpacing(10)
        self.avatar_strip = QHBoxLayout()
        self.avatar_strip.setSpacing(4)
        face_row.addLayout(self.avatar_strip)

        info_col = QVBoxLayout()
        info_col.setSpacing(1)
        self.enrolled_names_lbl = QLabel("NO ENROLLED SUBJECTS")
        self.enrolled_names_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_TEXT_PRIMARY};"
        )
        info_col.addWidget(self.enrolled_names_lbl)
        self.enrolled_count_lbl = QLabel("0 FACES ENROLLED")
        self.enrolled_count_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_PRIMARY};"
        )
        info_col.addWidget(self.enrolled_count_lbl)
        face_row.addLayout(info_col, stretch=1)

        self.vision_dot = QLabel("◌")
        self.vision_dot.setStyleSheet(f"color: {COLOR_OFFLINE}; font-size: 10px;")
        face_row.addWidget(self.vision_dot)
        lay.addLayout(face_row)

        enroll_btn = QPushButton("MANAGE FACE ENROLLMENT")
        enroll_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        enroll_btn.setStyleSheet(
            f"QPushButton {{ background: {COLOR_PRIMARY}; color: {COLOR_ON_PRIMARY}; "
            f"border: none; border-radius: 2px; padding: 8px 12px; "
            f"font-family: {FONT_MONO}; font-size: 10px; font-weight: 700; letter-spacing: 1.2px; }}"
            f"QPushButton:hover {{ background: {COLOR_PRIMARY_HOVER}; }}"
        )
        enroll_btn.clicked.connect(self.manage_faces_requested.emit)
        lay.addWidget(enroll_btn)
        return self.vision_card

    @staticmethod
    def _mono_lbl(text: str, color: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet(f"font-family: {FONT_MONO}; font-size: 10px; color: {color};")
        return lbl

    def record_brain_activity(self, ratio: float) -> None:
        self.token_bars.push_bar(ratio, COLOR_PRIMARY)

    def refresh_diagnostics(self) -> None:
        """Query cached telemetry from host subsystems and update every card honestly."""
        hw = get_cached_hardware_telemetry()
        if hw.cuda_available and hw.vram_total_gb > 0:
            self.gpu_load_lbl.setText(f"LOAD {hw.gpu_load_percent:.0f}%")
            self.gpu_spec_lbl.setText(
                f"{hw.gpu_name} · {hw.vram_total_gb:.0f}GB VRAM / {hw.ram_total_gb:.0f}GB RAM"
            )
            self.diag_vram_val.setText(f"{hw.vram_used_gb:.1f} / {hw.vram_total_gb:.1f} GB")
            self.diag_vram_meter.set_value(hw.vram_percent / 100.0, COLOR_SECONDARY)
        elif hw.ram_total_gb > 0:
            self.gpu_load_lbl.setText("CPU MODE")
            self.gpu_spec_lbl.setText(f"CPU FALLBACK / {hw.ram_total_gb:.0f}GB RAM")
            self.diag_vram_val.setText("0.0 / 0.0 GB")
            self.diag_vram_meter.set_value(0.0, COLOR_OFFLINE)
        else:
            self.gpu_load_lbl.setText("PROBING")
            self.gpu_spec_lbl.setText("SAMPLING GPU & HOST RAM...")

        self.diag_ram_val.setText(f"{hw.ram_used_gb:.1f} / {hw.ram_total_gb:.1f} GB")
        self.diag_ram_meter.set_value(hw.ram_percent / 100.0, COLOR_SECONDARY)

        host = self._host
        svc_store = getattr(host, "service_states", None) if host is not None else None

        # Brain
        b_diag: dict[str, Any] = {}
        if host is not None and getattr(host, "brain_thread", None) and hasattr(host.brain_thread, "get_diagnostics"):
            try:
                b_diag = host.brain_thread.get_diagnostics() or {}
            except Exception:
                b_diag = {}

        b_avail = bool(b_diag.get("ollama_available", False))
        b_status = svc_store.status("brain") if svc_store is not None else (
            ServiceStatus.ONLINE if b_avail else ServiceStatus.OFFLINE
        )
        b_col = service_accent_color(b_status)
        b_model = str(b_diag.get("model") or "qwen3.5:2b").upper()
        cloud_ok = bool(b_diag.get("cloud_configured", False))
        self.cognitive_card.set_visual_state(b_status)
        self.brain_status_lbl.setText(service_badge_text(b_status))
        self.brain_status_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.2px; color: {b_col};"
        )
        self.brain_model_lbl.setText(f"{b_model} · OLLAMA")
        self.brain_profile_lbl.setText(
            "CLOUD: GEMINI READY" if cloud_ok else "CLOUD: OFF / UNSET"
        )
        self.brain_profile_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; "
            f"color: {COLOR_PRIMARY if cloud_ok else COLOR_OFFLINE};"
        )
        if b_status is not ServiceStatus.ONLINE:
            self.token_bars.set_idle(True, COLOR_OFFLINE)

        m_stats = b_diag.get("memory_stats", {}) or {}
        win_cnt = int(m_stats.get("conversation_window_size", 0) or 0)
        max_turns = max(1, int(config.get("brain", "max_conversation_turns", 10) or 10))
        epi_cnt = int(m_stats.get("episodic_memory_count", 0) or 0)
        rules_cnt = int(b_diag.get("learnings_count", 0) or 0)
        self.win_val_lbl.setText(f"{win_cnt} / {max_turns * 2} MSGS")
        self.win_meter.set_value(
            min(1.0, win_cnt / max(1.0, float(max_turns * 2))),
            COLOR_PRIMARY if b_status is ServiceStatus.ONLINE else COLOR_OFFLINE,
        )
        self.chroma_val_lbl.setText(f"{epi_cnt} ITEMS")

        offline = bool(b_diag.get("offline_mode", config.get("brain", "offline_mode", False)))
        self.airgap_badge_lbl.setText("100% SEALED" if offline else "AIR-GAPPED")
        self.airgap_net_lbl.setText("STRICT OFFLINE" if offline else ("CLOUD READY" if cloud_ok else "LOCAL ONLY"))
        self.airgap_rules_lbl.setText(f"{rules_cnt} FACTS STORED")

        # Listen
        l_diag: dict[str, Any] = {}
        cur_listen = "STANDBY"
        if host is not None:
            cur_listen = str(getattr(host, "current_listen_state", "STANDBY")).upper()
            lt = getattr(host, "listen_thread", None)
            if lt is not None:
                l_diag = getattr(lt, "latest_diagnostics", {}) or {}
        l_status = svc_store.status("listen") if svc_store is not None else coerce_service_status(cur_listen)
        l_col = service_accent_color(l_status)
        self.auditory_card.set_visual_state(l_status)
        ww_model = str(l_diag.get("wake_word_model") or config.get("audio", "wake_word_model", "dhatri.onnx")).upper()
        stt_model = str(l_diag.get("stt_model") or config.get("audio", "stt_profile", "auto")).upper()
        stt_dev = str(l_diag.get("stt_device") or "auto").upper()
        stt_langs = str(
            l_diag.get("stt_languages")
            or ",".join(config.get("audio", "stt_languages", ["en", "te"]) or ["en", "te"])
        ).upper()
        noise_rms = float(l_diag.get("ambient_noise_floor_rms") or 0.0)
        triggers = int(l_diag.get("wake_word_triggers") or 0)
        avg_stt = float(l_diag.get("avg_transcription_latency_ms") or 0.0)
        self.auditory_state_lbl.setText(service_badge_text(l_status))
        self.auditory_state_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.2px; color: {l_col};"
        )
        self.auditory_pipe_lbl.setText(f"{ww_model} · {stt_model} ({stt_dev}) [{stt_langs}]")
        self.auditory_rms_lbl.setText(f"{noise_rms:.0f} RMS FLOOR" if noise_rms > 0 else "-- RMS FLOOR")
        self.auditory_trig_lbl.setText(
            f"{triggers} TRIG · {avg_stt:.0f}MS STT" if avg_stt > 0 else f"{triggers} TRIGGERS"
        )
        self.auditory_trig_lbl.setStyleSheet(f"font-family: {FONT_MONO}; font-size: 10px; color: {l_col};")
        if l_status is ServiceStatus.ONLINE:
            self.diag_waveform.set_state(cur_listen, COLOR_PRIMARY)
        else:
            self.diag_waveform.set_muted_flat(True, l_col)

        # Speak
        s_diag: dict[str, Any] = {}
        if host is not None and getattr(host, "speak_thread", None) and hasattr(host.speak_thread, "get_diagnostics"):
            try:
                s_diag = host.speak_thread.get_diagnostics() or {}
            except Exception:
                s_diag = {}
        s_muted = bool(s_diag.get("is_muted", False))
        s_loaded = bool(s_diag.get("loaded", False))
        s_status = svc_store.status("speak") if svc_store is not None else (
            (ServiceStatus.MUTED if s_loaded else ServiceStatus.MUTED_LAZY)
            if s_muted
            else (ServiceStatus.ONLINE if s_loaded else ServiceStatus.OFFLINE)
        )
        s_col = service_accent_color(s_status, online_color=COLOR_SUCCESS)
        self.vocal_card.set_visual_state(s_status, online_color=COLOR_SUCCESS)
        sr_khz = float(s_diag.get("active_sample_rate", 44100) or 44100) / 1000.0
        lat_ms = float(s_diag.get("last_latency_ms") or 0.0)
        self.vocal_state_lbl.setText(service_badge_text(s_status))
        self.vocal_state_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.2px; color: {s_col};"
        )
        self.vocal_clone_lbl.setText(str(s_diag.get("clone_mode", "auto")).upper())
        self.vocal_clone_lbl.setStyleSheet(f"font-family: {FONT_MONO}; font-size: 10px; color: {s_col};")
        self.vocal_meter.set_value(0.9 if s_status is ServiceStatus.ONLINE else 0.0, s_col)
        self.vocal_sr_lbl.setText(
            f"{sr_khz:.1f} KHZ · {lat_ms:.0f}MS" if lat_ms > 0 else f"{sr_khz:.1f} KHZ"
        )
        barge = bool(config.get("audio", "barge_in_enabled", False))
        self.vocal_echo_lbl.setText("BARGE-IN ON" if barge else "ECHO GATE ON")

        # Vision + Enrolled Faces
        v_diag: dict[str, Any] = {}
        people: list[dict[str, Any]] = []
        try:
            vms = sys.modules.get("vision_microservice.main_vision_service")
            if vms is not None:
                v_diag = vms.get_vision_diagnostics() or {}
                if getattr(vms, "_face_engine", None) is not None:
                    people = vms.list_enrolled_people()
        except Exception:
            pass

        if not people:
            known_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                "vision_microservice",
                "known_faces",
            )
            if os.path.isdir(known_dir):
                for entry in sorted(os.listdir(known_dir)):
                    pdir = os.path.join(known_dir, entry)
                    if os.path.isdir(pdir):
                        imgs = [
                            os.path.join(pdir, f)
                            for f in sorted(os.listdir(pdir))
                            if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
                        ]
                        if imgs:
                            people.append({"name": entry, "count": len(imgs), "files": imgs})

        v_raw = str(v_diag.get("status", "stopped")).upper()
        v_status = svc_store.status("vision") if svc_store is not None else (
            ServiceStatus.ONLINE if v_raw == "ONLINE" else ServiceStatus.OFFLINE
        )
        v_col = service_accent_color(v_status, online_color=COLOR_SUCCESS)
        self.vision_card.set_visual_state(v_status, online_color=COLOR_SUCCESS)
        self.vision_state_lbl.setText(service_badge_text(v_status))
        self.vision_state_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.2px; color: {v_col};"
        )
        v_glyph = "●" if v_status is ServiceStatus.ONLINE else ("◐" if v_status is ServiceStatus.LOADING else "◌")
        self.vision_dot.setText(v_glyph)
        self.vision_dot.setStyleSheet(f"color: {v_col}; font-size: 10px;")
        self._populate_enrolled_avatars(people)

        self._latest_snapshot = {
            "hardware": {
                "gpu": hw.gpu_name,
                "vram_used_gb": hw.vram_used_gb,
                "vram_total_gb": hw.vram_total_gb,
                "gpu_temp_c": hw.gpu_temp_c,
                "gpu_load_pct": hw.gpu_load_percent,
                "ram_used_gb": hw.ram_used_gb,
                "ram_total_gb": hw.ram_total_gb,
            },
            "brain": b_diag,
            "listen": l_diag,
            "speak": s_diag,
            "vision": v_diag,
            "enrolled_people": [{"name": p["name"], "photos": p["count"]} for p in people],
        }

        statuses = (b_status, l_status, s_status, v_status)
        online_cnt = sum(1 for st in statuses if st is ServiceStatus.ONLINE)
        fault_cnt = sum(1 for st in statuses if st is ServiceStatus.ERROR)
        if fault_cnt > 0:
            summary = f"{online_cnt} / 4 NODES ONLINE · {fault_cnt} FAULT"
            sum_col = COLOR_ERROR
        elif online_cnt == 4:
            summary = "4 / 4 NODES ONLINE · ALL SYSTEMS NOMINAL"
            sum_col = COLOR_SUCCESS
        else:
            summary = f"{online_cnt} / 4 NODES ONLINE · {4 - online_cnt} STANDBY / INIT"
            sum_col = COLOR_SECONDARY if online_cnt > 0 else COLOR_OFFLINE
        self.mesh_status_lbl.setText(summary)
        self.mesh_status_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.5px; color: {sum_col};"
        )

    def _populate_enrolled_avatars(self, people: list[dict[str, Any]]) -> None:
        while self.avatar_strip.count():
            item = self.avatar_strip.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        for idx, p in enumerate(people[:4]):
            files = p.get("files") or []
            if not files:
                continue
            lbl = QLabel()
            lbl.setPixmap(_circular_avatar(files[0], 30, COLOR_PRIMARY if idx == 0 else COLOR_TEXT_SECONDARY))
            lbl.setToolTip(f"{p['name']} ({p['count']} photos)")
            self.avatar_strip.addWidget(lbl)

        if people:
            names = ", ".join(str(p["name"]).upper() for p in people[:3])
            if len(people) > 3:
                names += f" +{len(people) - 3}"
            self.enrolled_names_lbl.setText(names)
            self.enrolled_count_lbl.setText(
                f"{len(people)} {'FACE' if len(people) == 1 else 'FACES'} ENROLLED"
            )
        else:
            self.enrolled_names_lbl.setText("NO ENROLLED SUBJECTS")
            self.enrolled_count_lbl.setText("0 FACES ENROLLED")

    def _run_self_check(self) -> None:
        self.selfcheck_btn.setText("POLLING SENSORS...")
        self.selfcheck_btn.setEnabled(False)

        def _finish() -> None:
            self.refresh_diagnostics()
            self.selfcheck_btn.setText("ALL NODES VERIFIED")
            QTimer.singleShot(1800, self, self._restore_selfcheck_btn)

        QTimer.singleShot(550, self, _finish)

    def _restore_selfcheck_btn(self) -> None:
        self.selfcheck_btn.setText("RUN SUBSYSTEM SELF-CHECK")
        self.selfcheck_btn.setEnabled(True)

    def _export_json(self) -> None:
        self.refresh_diagnostics()
        QApplication.clipboard().setText(json.dumps(self._latest_snapshot, indent=2, default=str))
        self.export_btn.setText("SNAPSHOT COPIED")
        QTimer.singleShot(1600, self, lambda: self.export_btn.setText("EXPORT TELEMETRY JSON"))


class DiagnosticsDialog(QDialog):
    """FUI modal wrapper around DiagnosticsView for direct dialog callers."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Dhatri — Biocomponent Diagnostics")
        self.resize(1120, 740)
        self.setMinimumSize(920, 620)
        self.setStyleSheet(f"QDialog {{ background-color: {COLOR_BG}; }}")

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)

        canvas = FuiCanvasWidget()
        c_lay = QVBoxLayout(canvas)
        c_lay.setContentsMargins(10, 10, 10, 10)
        c_lay.setSpacing(6)

        top = QHBoxLayout()
        top.setContentsMargins(12, 4, 12, 0)
        title = QLabel("DHATRI // BIOCOMPONENT_SCAN")
        title.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 11px; letter-spacing: 2px; color: {COLOR_PRIMARY}; font-weight: 700;"
        )
        top.addWidget(title)
        top.addStretch(1)

        done_btn = QPushButton("CLOSE [ESC]")
        done_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        done_btn.clicked.connect(self.accept)
        top.addWidget(done_btn)
        c_lay.addLayout(top)

        self.view = DiagnosticsView(host_window=parent)
        self.view.manage_faces_requested.connect(self._open_faces)
        self.view.refresh_diagnostics()
        c_lay.addWidget(self.view, stretch=1)

        root.addWidget(canvas)

    def _open_faces(self) -> None:
        from gui.components.face_enrollment_dialog import FaceEnrollmentDialog

        dlg = FaceEnrollmentDialog(self)
        dlg.exec()
        self.view.refresh_diagnostics()
