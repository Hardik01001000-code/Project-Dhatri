"""Centered Detroit: Become Human / CyberLife FUI Dhatri Android Core Widget.

Renders the custom Chibi Dhatri portraits with a feathered radial blend mask,
counter-rotating concentric HUD reticle rings, live volumetric state glow,
12-bar RMS audio waveform, cinematic live subtitle card, and 5-state mood
expression selector (Calm, Thinking, Warm, Alert, Cooldown).
"""

from __future__ import annotations

import os
import re
from typing import Dict

from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from gui.components.fui_widgets import AudioWaveformWidget, HudGlassFrame
from gui.styles import (
    COLOR_ERROR,
    COLOR_ON_PRIMARY,
    COLOR_PRIMARY,
    COLOR_SECONDARY,
    COLOR_SUCCESS,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    FONT_BODY,
    FONT_MONO,
)

_ASSETS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")

EXPRESSION_CONFIGS: Dict[str, Dict[str, str]] = {
    "neutral": {
        "file": "dhatri_neutral.jpg",
        "pill_title": "Calm",
        "led_label": "CALM",
        "speaking": "DHATRI // SYNTHETIC CORE",
        "status": "Armed & listening locally — 14ms latency · 99.4% confidence",
        "subtitle": "Armed and standing by locally. Say 'Dhatri' or send a directive.",
        "color": COLOR_PRIMARY,
    },
    "thinking": {
        "file": "dhatri_thinking.jpg",
        "pill_title": "Thinking",
        "led_label": "PROCESSING",
        "speaking": "COGNITIVE_CORE // COMPUTING",
        "status": "Querying local ChromaDB episodic vectors & Ollama...",
        "subtitle": "Indexing episodic vector embeddings and synthesizing response...",
        "color": COLOR_PRIMARY,
    },
    "playful": {
        "file": "dhatri_playful.jpg",
        "pill_title": "Warm",
        "led_label": "ENGAGED",
        "speaking": "AUDIO_SYNTH // SPEAKING",
        "status": "Engaged & speaking via OpenVoice V2 / MeloTTS",
        "subtitle": "All systems ready. Voice synthesis pipeline active.",
        "color": COLOR_SUCCESS,
    },
    "alert": {
        "file": "dhatri_alert.jpg",
        "pill_title": "Alert",
        "led_label": "ALERT",
        "speaking": "OPTIC_AUDIO // ACTIVE",
        "status": "New visual or acoustic stimulus detected in frame",
        "subtitle": "Active capture — listening closely to your input.",
        "color": COLOR_SECONDARY,
    },
    "error": {
        "file": "dhatri_error.jpg",
        "pill_title": "Cooldown",
        "led_label": "COOLDOWN",
        "speaking": "SYS_FAULT // COOLDOWN",
        "status": "Subsystem recovery / safe local fallback active",
        "subtitle": "Audio or compute subsystem recovering — local safe mode active.",
        "color": COLOR_ERROR,
    },
}


def _load_feathered_pixmap(filepath: str, size: int) -> QPixmap:
    """Load an avatar image scaled smoothly and masked with a radial fade."""
    src = QPixmap(filepath)
    if src.isNull():
        return QPixmap()

    scaled = src.scaled(
        size,
        size,
        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
        Qt.TransformationMode.SmoothTransformation,
    )
    if scaled.width() > size or scaled.height() > size:
        x = max(0, (scaled.width() - size) // 2)
        y = max(0, int((scaled.height() - size) * 0.15))
        scaled = scaled.copy(x, y, size, size)

    out = QPixmap(size, size)
    out.fill(Qt.GlobalColor.transparent)

    painter = QPainter(out)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

    # Clip smoothly with feathered radial mask (matching CSS chibi-blend)
    mask = QPixmap(size, size)
    mask.fill(Qt.GlobalColor.transparent)
    mp = QPainter(mask)
    mp.setRenderHint(QPainter.RenderHint.Antialiasing)
    center = QPointF(size * 0.5, size * 0.44)
    grad = QRadialGradient(center, size * 0.48)
    grad.setColorAt(0.0, QColor(0, 0, 0, 255))
    grad.setColorAt(0.56, QColor(0, 0, 0, 245))
    grad.setColorAt(0.84, QColor(0, 0, 0, 110))
    grad.setColorAt(1.0, QColor(0, 0, 0, 0))
    mp.fillRect(0, 0, size, size, QBrush(grad))
    mp.end()

    painter.drawPixmap(0, 0, scaled)
    painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
    painter.drawPixmap(0, 0, mask)
    painter.end()
    return out


class DhatriAvatarStage(QWidget):
    """Paints the volumetric glow, counter-rotating HUD rings, and blended avatar."""

    def __init__(self, compact: bool = False, parent=None) -> None:
        super().__init__(parent)
        self._compact = compact
        self._expression = "neutral"
        self._color = QColor(COLOR_PRIMARY)
        self._angle_cw = 0.0
        self._angle_ccw = 360.0
        self._rms = 0.0
        self._cache: dict[tuple[str, int], QPixmap] = {}

        if compact:
            self.setFixedSize(256, 256)
        else:
            self.setFixedSize(390, 390)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(33)  # ~30 FPS subtle orbital rotation

    def set_expression(self, expr: str, color: str | None = None) -> None:
        if expr in EXPRESSION_CONFIGS:
            self._expression = expr
        cfg = EXPRESSION_CONFIGS[self._expression]
        self._color = QColor(color or cfg["color"])
        self.update()

    def set_rms(self, rms: float) -> None:
        self._rms = max(0.0, float(rms))

    def _tick(self) -> None:
        self._angle_cw = (self._angle_cw + 0.28) % 360.0
        self._angle_ccw = (self._angle_ccw - 0.20) % 360.0
        self.update()

    def _get_avatar_pixmap(self, size: int) -> QPixmap:
        key = (self._expression, size)
        pix = self._cache.get(key)
        if pix is not None:
            return pix
        fname = EXPRESSION_CONFIGS[self._expression]["file"]
        fpath = os.path.join(_ASSETS_DIR, fname)
        pix = _load_feathered_pixmap(fpath, size)
        if not pix.isNull():
            self._cache[key] = pix
        return pix

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        w = float(self.width())
        h = float(self.height())
        center = QPointF(w * 0.5, h * 0.48)
        dim = min(w, h)

        # 1. Volumetric backlight
        glow_r = dim * 0.48
        glow = QRadialGradient(center, glow_r)
        c_core = QColor(self._color)
        c_core.setAlpha(60)
        c_mid = QColor(self._color)
        c_mid.setAlpha(20)
        glow.setColorAt(0.0, c_core)
        glow.setColorAt(0.55, c_mid)
        glow.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(glow))
        painter.drawEllipse(center, glow_r, glow_r)

        # 2. Counter-rotating concentric HUD rings
        outer_r = dim * 0.45
        mid_r = dim * 0.39
        inner_r = dim * 0.33

        painter.save()
        painter.translate(center)
        painter.rotate(self._angle_cw)
        outer_col = QColor(self._color)
        outer_col.setAlpha(68)
        pen_outer = QPen(outer_col, 1.1)
        pen_outer.setDashPattern([14.0, 8.0, 3.0, 8.0])
        painter.setPen(pen_outer)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QPointF(0.0, 0.0), outer_r, outer_r)

        # Cardinal index ticks on outer ring
        tick_pen = QPen(self._color, 1.5)
        painter.setPen(tick_pen)
        painter.drawLine(QPointF(0.0, -outer_r - 5), QPointF(0.0, -outer_r + 7))
        painter.drawLine(QPointF(0.0, outer_r - 7), QPointF(0.0, outer_r + 5))
        painter.restore()

        painter.save()
        painter.translate(center)
        painter.rotate(self._angle_ccw)
        pen_mid = QPen(QColor(255, 255, 255, 24), 1.0)
        pen_mid.setDashPattern([5.0, 5.0])
        painter.setPen(pen_mid)
        painter.drawEllipse(QPointF(0.0, 0.0), mid_r, mid_r)

        if not self._compact:
            inner_col = QColor(self._color)
            inner_col.setAlpha(82)
            pen_inner = QPen(inner_col, 1.2)
            pen_inner.setDashPattern([46.0, 20.0])
            painter.setPen(pen_inner)
            painter.drawEllipse(QPointF(0.0, 0.0), inner_r, inner_r)
        painter.restore()

        # 3. Centered Feathered Chibi Portrait
        img_size = int(dim * (0.86 if self._compact else 0.90))
        pix = self._get_avatar_pixmap(img_size)
        if not pix.isNull():
            ix = int((w - img_size) * 0.5)
            iy = int(center.y() - img_size * 0.48)
            painter.drawPixmap(ix, iy, pix)


class DhatriCoreWidget(QWidget):
    """Unified Detroit-style Android Core centerpiece for Hero and Multimodal modes."""

    expression_changed = pyqtSignal(str)

    def __init__(self, compact: bool = False, parent=None) -> None:
        super().__init__(parent)
        self._compact = compact
        self._expression = "neutral"
        self._user_locked_mood = False
        self._live_subtitle = ""
        self._live_status_override = ""

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 4, 6, 4)
        root.setSpacing(6 if compact else 8)
        root.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # Avatar Stage + floating bottom LED pill (compact mode)
        stage_wrap = QWidget()
        stage_lay = QVBoxLayout(stage_wrap)
        stage_lay.setContentsMargins(0, 0, 0, 0)
        stage_lay.setSpacing(0)
        stage_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.stage = DhatriAvatarStage(compact=compact)
        stage_lay.addWidget(self.stage, alignment=Qt.AlignmentFlag.AlignCenter)

        if compact:
            self.led_pill = QLabel("● CALM")
            self.led_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.led_pill.setStyleSheet(
                f"background: rgba(14, 18, 26, 0.85); border: 1px solid rgba(56, 189, 248, 0.35); "
                f"border-radius: 10px; padding: 2px 10px; font-family: {FONT_MONO}; "
                f"font-size: 10px; letter-spacing: 1.5px; color: {COLOR_PRIMARY};"
            )
            stage_lay.addWidget(self.led_pill, alignment=Qt.AlignmentFlag.AlignCenter)
        else:
            self.led_pill = None

        root.addWidget(stage_wrap, alignment=Qt.AlignmentFlag.AlignCenter)

        if not compact:
            # Minimal floating name & status lockup (Hero Screen 1)
            self.core_tag_lbl = QLabel("DHATRI // SYNTHETIC CORE")
            self.core_tag_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.core_tag_lbl.setStyleSheet(
                f"font-family: {FONT_MONO}; font-size: 11px; letter-spacing: 2px; "
                f"color: {COLOR_PRIMARY}; font-weight: 600;"
            )
            root.addWidget(self.core_tag_lbl)

            self.status_lbl = QLabel(EXPRESSION_CONFIGS["neutral"]["status"])
            self.status_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.status_lbl.setWordWrap(True)
            self.status_lbl.setStyleSheet(
                f"font-family: {FONT_BODY}; font-size: 13px; color: {COLOR_TEXT_SECONDARY};"
            )
            root.addWidget(self.status_lbl)
            self.subtitle_card = None
            self.speaking_lbl = None
            self.subtitle_lbl = None
        else:
            self.core_tag_lbl = None
            self.status_lbl = None

        # Live 12-bar Audio Waveform
        self.waveform = AudioWaveformWidget(bar_count=12)
        root.addWidget(self.waveform, alignment=Qt.AlignmentFlag.AlignCenter)

        if compact:
            # Translucent Cinematic Subtitle Bar (Screen 2)
            self.subtitle_card = HudGlassFrame(
                corner_color=COLOR_PRIMARY,
                corner_alpha=150,
                corner_size=7,
                top_accent_color=COLOR_PRIMARY,
                bg_alpha=150,
            )
            self.subtitle_card.setMinimumWidth(280)
            self.subtitle_card.setMaximumWidth(350)
            self.subtitle_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
            sub_lay = QVBoxLayout(self.subtitle_card)
            sub_lay.setContentsMargins(14, 10, 14, 12)
            sub_lay.setSpacing(6)

            self.speaking_lbl = QLabel("DHATRI // STANDBY")
            self.speaking_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.speaking_lbl.setStyleSheet(
                f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.8px; "
                f"color: {COLOR_PRIMARY}; font-weight: 600;"
            )
            sub_lay.addWidget(self.speaking_lbl)

            self.subtitle_lbl = QLabel("“Armed and standing by locally. Ready for your command.”")
            self.subtitle_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.subtitle_lbl.setWordWrap(True)
            self.subtitle_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
            self.subtitle_lbl.setStyleSheet(
                f"font-family: {FONT_BODY}; font-size: 12px; line-height: 1.4; color: {COLOR_TEXT_PRIMARY};"
            )
            sub_lay.addWidget(self.subtitle_lbl)
            root.addWidget(self.subtitle_card, alignment=Qt.AlignmentFlag.AlignCenter)

        # 5-State Mood Pills Palette
        palette_frame = QFrame()
        palette_frame.setStyleSheet(
            "QFrame { background: rgba(14, 18, 26, 0.72); border: 1px solid rgba(255, 255, 255, 0.08); "
            "border-radius: 16px; }"
        )
        p_lay = QHBoxLayout(palette_frame)
        p_lay.setContentsMargins(4, 3, 4, 3)
        p_lay.setSpacing(3 if compact else 4)

        self._mood_buttons: Dict[str, QPushButton] = {}
        for key in ("neutral", "thinking", "playful", "alert", "error"):
            cfg = EXPRESSION_CONFIGS[key]
            btn = QPushButton(cfg["pill_title"].upper())
            btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            btn.clicked.connect(lambda _=False, k=key: self._on_mood_pill_clicked(k))
            p_lay.addWidget(btn)
            self._mood_buttons[key] = btn

        root.addWidget(palette_frame, alignment=Qt.AlignmentFlag.AlignCenter)
        self.set_expression("neutral")

    def _on_mood_pill_clicked(self, key: str) -> None:
        self._user_locked_mood = key != "neutral"
        self._live_subtitle = ""
        self._live_status_override = ""
        self.set_expression(key)
        self.expression_changed.emit(key)

    def set_expression(self, expr: str, status_override: str | None = None) -> None:
        if expr not in EXPRESSION_CONFIGS:
            expr = "neutral"
        self._expression = expr
        cfg = EXPRESSION_CONFIGS[expr]
        accent = cfg["color"]

        self.stage.set_expression(expr, accent)
        self.waveform.set_color(accent)

        if self.led_pill is not None:
            self.led_pill.setText(f"● {cfg['led_label']}")
            self.led_pill.setStyleSheet(
                f"background: rgba(14, 18, 26, 0.88); border: 1px solid {accent}; "
                f"border-radius: 10px; padding: 2px 10px; font-family: {FONT_MONO}; "
                f"font-size: 10px; letter-spacing: 1.5px; color: {accent}; font-weight: 600;"
            )

        if self.status_lbl is not None:
            self.status_lbl.setText(status_override or self._live_status_override or cfg["status"])
        if self.core_tag_lbl is not None:
            self.core_tag_lbl.setStyleSheet(
                f"font-family: {FONT_MONO}; font-size: 11px; letter-spacing: 2px; "
                f"color: {accent}; font-weight: 600;"
            )

        if self.speaking_lbl is not None and self.subtitle_lbl is not None:
            self.speaking_lbl.setText(cfg["speaking"])
            self.speaking_lbl.setStyleSheet(
                f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.8px; "
                f"color: {accent}; font-weight: 600;"
            )
            sub_txt = self._live_subtitle or cfg["subtitle"]
            self.subtitle_lbl.setText(f"“{sub_txt}”" if not sub_txt.startswith("“") else sub_txt)

        pad = "3px 8px" if self._compact else "4px 11px"
        fsize = "10px" if self._compact else "10px"
        for k, btn in self._mood_buttons.items():
            active = k == expr
            if active:
                btn.setStyleSheet(
                    f"QPushButton {{ background-color: {accent}; color: {COLOR_ON_PRIMARY}; "
                    f"border: none; border-radius: 11px; padding: {pad}; font-family: {FONT_MONO}; "
                    f"font-size: {fsize}; font-weight: 700; letter-spacing: 0.8px; }}"
                )
            else:
                btn.setStyleSheet(
                    f"QPushButton {{ background: transparent; color: {COLOR_TEXT_SECONDARY}; "
                    f"border: none; border-radius: 11px; padding: {pad}; font-family: {FONT_MONO}; "
                    f"font-size: {fsize}; font-weight: 500; letter-spacing: 0.8px; }}"
                    f"QPushButton:hover {{ color: {accent}; }}"
                )

    @pyqtSlot(str)
    def update_ai_state(self, state: str, detail: str = "") -> None:
        """Map Dhatri runtime states to CyberLife android expressions."""
        upper = (state or "STANDBY").upper()
        self.waveform.set_state(upper)
        if upper == "RECORDING":
            self._user_locked_mood = False
            self._live_status_override = detail or "Capturing voice command locally..."
            self.set_expression("alert", self._live_status_override)
        elif upper == "PROCESSING":
            self._user_locked_mood = False
            self._live_status_override = detail or "Reasoning locally with Ollama + ChromaDB..."
            self.set_expression("thinking", self._live_status_override)
        elif upper == "SPEAKING":
            self._user_locked_mood = False
            self._live_status_override = detail or "Speaking via MeloTTS + OpenVoice V2..."
            self.set_expression("playful", self._live_status_override)
        elif upper in ("MIC_ERROR", "RECOVERING", "ERROR"):
            self._user_locked_mood = False
            self._live_status_override = detail or "Subsystem recovery active — check diagnostics"
            self.set_expression("error", self._live_status_override)
        else:
            if not self._user_locked_mood:
                self._live_status_override = detail or ""
                if upper == "WAKEWORD":
                    self.set_expression(
                        "neutral",
                        detail or "Armed & listening locally for 'Dhatri' wake word",
                    )
                else:
                    self.set_expression("neutral", detail or "Standby — microphone paused")

    def set_live_subtitle(self, text: str) -> None:
        raw = re.sub(r"```[\s\S]*?```", "", text or "")
        raw = re.sub(r"`([^`]+)`", r"\1", raw)
        clean = " ".join(raw.strip().split())
        if len(clean) > 105:
            clean = clean[:102].rstrip() + "..."
        self._live_subtitle = clean
        if self.subtitle_lbl is not None and clean:
            self.subtitle_lbl.setText(f"“{clean}”")

    def set_idle_status(self, status_text: str) -> None:
        self._live_status_override = status_text
        if self.status_lbl is not None and not self._user_locked_mood:
            self.status_lbl.setText(status_text)

    @pyqtSlot(float)
    def update_rms(self, rms: float) -> None:
        self.stage.set_rms(rms)
        self.waveform.set_rms(rms)
