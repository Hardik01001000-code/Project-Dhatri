"""Project Dhatri — CyberLife FUI Design System & Stylesheets.

Implements the color tokens, installed-font resolution, service-readiness
grey-out selectors, and smoked-glass tactical UI styles.
"""

from __future__ import annotations

import os
from functools import lru_cache

# --- Core CyberLife FUI Color Tokens ---
COLOR_BG = "#07090D"
COLOR_SURFACE_DIM = "#0A0D14"
COLOR_SURFACE = "#0E121A"
COLOR_SURFACE_CONTAINER = "#131924"

COLOR_PRIMARY = "#38BDF8"        # Ice-Cyan (Active AI, optics, neural links)
COLOR_PRIMARY_HOVER = "#7DD3FC"
COLOR_ON_PRIMARY = "#07090D"
COLOR_SECONDARY = "#F59E0B"      # Amber (Loading, hardware load, thermal, alerts)
COLOR_SUCCESS = "#34D399"        # Emerald (Engaged, verified, speaking)
COLOR_ERROR = "#F87171"          # Coral (Interrupt, critical, fault)

COLOR_TEXT_PRIMARY = "#F0F6FC"
COLOR_TEXT_SECONDARY = "#94A3B8"
COLOR_TEXT_MUTED = "#8896AB"

COLOR_OFFLINE = "#526072"        # Desaturated slate (Offline / uninitialized / muted)
COLOR_OFFLINE_DIM = "#3D4959"
COLOR_OFFLINE_BORDER = "rgba(148, 163, 184, 0.16)"
COLOR_OFFLINE_BG = "rgba(14, 18, 26, 0.38)"

COLOR_BORDER = "#1E2636"
COLOR_OUTLINE = "#2B364A"
COLOR_BORDER_SUBTLE = "#141A24"

# Legacy constant aliases kept for any external imports
COLOR_BG_DARK = COLOR_BG
COLOR_SURFACE_LIGHT = COLOR_SURFACE_CONTAINER
COLOR_CYAN = COLOR_PRIMARY
COLOR_VIOLET = COLOR_PRIMARY
COLOR_PINK = COLOR_ERROR
COLOR_EMERALD = COLOR_SUCCESS
COLOR_AMBER = COLOR_SECONDARY

_DISPLAY_CANDIDATES = ("Space Grotesk", "Bahnschrift", "Segoe UI")
_BODY_CANDIDATES = ("Inter", "Segoe UI")
_MONO_CANDIDATES = ("JetBrains Mono", "Cascadia Mono", "Consolas", "Courier New")

FONT_DISPLAY = "'Space Grotesk', 'Bahnschrift', 'Segoe UI', sans-serif"
FONT_BODY = "'Inter', 'Segoe UI', sans-serif"
FONT_MONO = "'JetBrains Mono', 'Cascadia Mono', 'Consolas', monospace"

_CHECK_ICON_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "assets", "icons", "check.svg"
).replace("\\", "/")


@lru_cache(maxsize=8)
def _installed_families() -> frozenset[str]:
    try:
        from PyQt6.QtGui import QFontDatabase
        from PyQt6.QtWidgets import QApplication

        if QApplication.instance() is None:
            return frozenset()
        return frozenset(QFontDatabase.families())
    except Exception:
        return frozenset()


def resolve_font_family(candidates: tuple[str, ...], fallback: str) -> str:
    """Return the first installed font family for direct QPainter / QFont usage."""
    fams = _installed_families()
    if fams:
        for name in candidates:
            if name in fams:
                return name
    return fallback


def mono_font_name() -> str:
    return resolve_font_family(_MONO_CANDIDATES, "Consolas")


def display_font_name() -> str:
    return resolve_font_family(_DISPLAY_CANDIDATES, "Bahnschrift")


def body_font_name() -> str:
    return resolve_font_family(_BODY_CANDIDATES, "Segoe UI")


DARK_THEME_QSS = f"""
/* Global Window & Base Widgets */
QMainWindow, QWidget#centralWidget {{
    background-color: {COLOR_BG};
    color: {COLOR_TEXT_PRIMARY};
    font-family: {FONT_BODY};
    font-size: 13px;
}}

QWidget {{
    outline: none;
    color: {COLOR_TEXT_PRIMARY};
}}

/* Transparent FUI Header */
QFrame#headerBar {{
    background-color: rgba(7, 9, 13, 0.84);
    border: none;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
}}

/* Smoked Glass Panels */
QFrame#cardPanel, QFrame#sidebarPanel, QFrame#hudGlass {{
    background-color: rgba(14, 18, 26, 0.62);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 2px;
}}

/* Scrollbars (Vertical + Horizontal) */
QScrollBar:vertical {{
    border: none;
    background: transparent;
    width: 6px;
    margin: 4px 0px;
}}

QScrollBar::handle:vertical {{
    background: rgba(56, 189, 248, 0.28);
    min-height: 24px;
    border-radius: 3px;
}}

QScrollBar::handle:vertical:hover {{
    background: {COLOR_PRIMARY};
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    height: 0px;
    background: transparent;
}}

QScrollBar:horizontal {{
    border: none;
    background: transparent;
    height: 6px;
    margin: 0px 4px;
}}

QScrollBar::handle:horizontal {{
    background: rgba(56, 189, 248, 0.28);
    min-width: 24px;
    border-radius: 3px;
}}

QScrollBar::handle:horizontal:hover {{
    background: {COLOR_PRIMARY};
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    width: 0px;
    background: transparent;
}}

/* Tactical Pill & Action Buttons */
QPushButton {{
    font-family: {FONT_MONO};
    font-size: 11px;
    font-weight: 500;
    color: {COLOR_TEXT_SECONDARY};
    background-color: rgba(14, 18, 26, 0.58);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 2px;
    padding: 6px 12px;
}}

QPushButton:hover {{
    color: {COLOR_PRIMARY};
    background-color: rgba(56, 189, 248, 0.10);
    border: 1px solid rgba(56, 189, 248, 0.40);
}}

QPushButton:pressed {{
    background-color: rgba(56, 189, 248, 0.20);
}}

QPushButton:disabled {{
    color: {COLOR_OFFLINE};
    background-color: {COLOR_OFFLINE_BG};
    border: 1px solid {COLOR_OFFLINE_BORDER};
}}

/* Header Navigation Pill Buttons */
QPushButton#navPill,
QPushButton#visionToggleBtn,
QPushButton#listenToggleBtn,
QPushButton#muteToggleBtn {{
    border-radius: 12px;
    padding: 0px 10px;
    min-height: 24px;
    max-height: 24px;
    font-size: 10px;
    letter-spacing: 0.8px;
}}

QPushButton#navPill:checked {{
    color: {COLOR_PRIMARY};
    background-color: rgba(56, 189, 248, 0.15);
    border: 1px solid rgba(56, 189, 248, 0.55);
    font-weight: 600;
}}

/* Service-Readiness Grey-Out Rules for Header Toggles */
QPushButton#visionToggleBtn[serviceState="offline"],
QPushButton#listenToggleBtn[serviceState="offline"],
QPushButton#muteToggleBtn[serviceState="offline"],
QPushButton#visionToggleBtn[serviceState="muted"],
QPushButton#listenToggleBtn[serviceState="muted"],
QPushButton#muteToggleBtn[serviceState="muted"] {{
    color: {COLOR_OFFLINE};
    background-color: rgba(14, 18, 26, 0.35);
    border: 1px solid rgba(148, 163, 184, 0.18);
    font-weight: 500;
}}

QPushButton#visionToggleBtn[serviceState="offline"]:hover,
QPushButton#listenToggleBtn[serviceState="offline"]:hover,
QPushButton#muteToggleBtn[serviceState="offline"]:hover,
QPushButton#muteToggleBtn[serviceState="muted"]:hover {{
    color: {COLOR_TEXT_PRIMARY};
    background-color: rgba(148, 163, 184, 0.12);
    border: 1px solid rgba(148, 163, 184, 0.42);
}}

QPushButton#visionToggleBtn[serviceState="loading"],
QPushButton#listenToggleBtn[serviceState="loading"],
QPushButton#muteToggleBtn[serviceState="loading"] {{
    color: {COLOR_SECONDARY};
    background-color: rgba(245, 158, 11, 0.08);
    border: 1px dashed rgba(245, 158, 11, 0.50);
    font-weight: 600;
}}

QPushButton#visionToggleBtn[serviceState="degraded"],
QPushButton#listenToggleBtn[serviceState="degraded"],
QPushButton#muteToggleBtn[serviceState="degraded"] {{
    color: {COLOR_SECONDARY};
    background-color: rgba(245, 158, 11, 0.12);
    border: 1px solid rgba(245, 158, 11, 0.48);
    font-weight: 600;
}}

QPushButton#visionToggleBtn[serviceState="error"],
QPushButton#listenToggleBtn[serviceState="error"],
QPushButton#muteToggleBtn[serviceState="error"] {{
    color: {COLOR_ERROR};
    background-color: rgba(248, 113, 113, 0.12);
    border: 1px solid rgba(248, 113, 113, 0.50);
    font-weight: 600;
}}

QPushButton#visionToggleBtn[serviceState="online"],
QPushButton#listenToggleBtn[serviceState="online"],
QPushButton#muteToggleBtn[serviceState="online"] {{
    color: {COLOR_PRIMARY};
    background-color: rgba(56, 189, 248, 0.15);
    border: 1px solid rgba(56, 189, 248, 0.55);
    font-weight: 600;
}}

QPushButton#muteToggleBtn:checked {{
    color: {COLOR_OFFLINE};
    background-color: rgba(248, 113, 113, 0.08);
    border: 1px solid rgba(248, 113, 113, 0.38);
}}

/* Primary Cyan CTA */
QPushButton#primaryCta, QPushButton#sendBtn {{
    background-color: {COLOR_PRIMARY};
    color: {COLOR_ON_PRIMARY};
    border: 1px solid {COLOR_PRIMARY};
    border-radius: 16px;
    font-family: {FONT_MONO};
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.2px;
    padding: 6px 18px;
}}

QPushButton#primaryCta:hover, QPushButton#sendBtn:hover {{
    background-color: {COLOR_PRIMARY_HOVER};
    border-color: {COLOR_PRIMARY_HOVER};
}}

QPushButton#primaryCta:disabled, QPushButton#sendBtn:disabled {{
    background-color: rgba(255, 255, 255, 0.06);
    color: {COLOR_OFFLINE};
    border: 1px solid {COLOR_OFFLINE_BORDER};
}}

/* Floating Capsule Input Bar (dynamic property replaces unsupported :focus-within) */
QFrame#inputCapsule {{
    background-color: rgba(14, 18, 26, 0.80);
    border: 1px solid rgba(255, 255, 255, 0.11);
    border-radius: 26px;
}}

QFrame#inputCapsule[focused="true"] {{
    border: 1px solid rgba(56, 189, 248, 0.65);
    background-color: rgba(14, 18, 26, 0.94);
}}

QTextEdit#chatInput {{
    background-color: transparent;
    color: {COLOR_TEXT_PRIMARY};
    font-family: {FONT_BODY};
    font-size: 13px;
    border: none;
    padding: 4px 4px;
    selection-background-color: {COLOR_PRIMARY};
    selection-color: {COLOR_ON_PRIMARY};
}}

/* Shared Input & Form Controls */
QComboBox, QSpinBox, QLineEdit {{
    background-color: {COLOR_BG};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 2px;
    padding: 6px 10px;
    min-height: 20px;
    font-size: 12px;
}}

QComboBox:hover, QSpinBox:hover, QLineEdit:hover {{
    border-color: rgba(56, 189, 248, 0.35);
}}

QComboBox:focus, QSpinBox:focus, QLineEdit:focus {{
    border-color: {COLOR_PRIMARY};
}}

QComboBox:disabled, QSpinBox:disabled, QLineEdit:disabled {{
    color: {COLOR_OFFLINE};
    background-color: {COLOR_SURFACE_DIM};
    border-color: rgba(255, 255, 255, 0.06);
}}

QComboBox QAbstractItemView {{
    background-color: {COLOR_SURFACE};
    color: {COLOR_TEXT_PRIMARY};
    selection-background-color: rgba(56, 189, 248, 0.25);
    border: 1px solid rgba(56, 189, 248, 0.35);
}}

QSlider::groove:horizontal {{
    height: 4px;
    background: {COLOR_SURFACE_CONTAINER};
    border-radius: 2px;
}}

QSlider::sub-page:horizontal {{
    background: {COLOR_PRIMARY};
    border-radius: 2px;
}}

QSlider::handle:horizontal {{
    background: {COLOR_TEXT_PRIMARY};
    border: 1px solid {COLOR_PRIMARY};
    width: 14px;
    margin-top: -5px;
    margin-bottom: -5px;
    border-radius: 2px;
}}

QCheckBox {{
    color: {COLOR_TEXT_PRIMARY};
    font-size: 12px;
    spacing: 8px;
}}

QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border-radius: 2px;
    border: 1px solid rgba(255, 255, 255, 0.24);
    background-color: {COLOR_BG};
}}

QCheckBox::indicator:hover {{
    border-color: {COLOR_PRIMARY};
}}

QCheckBox::indicator:checked {{
    background-color: {COLOR_PRIMARY};
    border-color: {COLOR_PRIMARY_HOVER};
    image: url({_CHECK_ICON_PATH});
}}

/* Labels & Headers */
QLabel {{
    color: {COLOR_TEXT_PRIMARY};
    background-color: transparent;
}}

QLabel#brandTitle {{
    font-family: {FONT_DISPLAY};
    font-size: 15px;
    font-weight: 700;
    letter-spacing: 3px;
    color: {COLOR_TEXT_PRIMARY};
}}

QLabel#brandSubtitle {{
    font-family: {FONT_MONO};
    font-size: 10px;
    font-weight: 500;
    color: {COLOR_PRIMARY};
    letter-spacing: 1.4px;
}}

QToolTip {{
    background-color: {COLOR_SURFACE_CONTAINER};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 2px;
    padding: 5px 9px;
    font-family: {FONT_MONO};
    font-size: 11px;
}}
"""
