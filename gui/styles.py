"""Project Dhatri — CyberLife FUI Design System & Stylesheets.

Implements the color tokens, typography hierarchy, and smoked-glass tactical UI
styles derived from the Project Dhatri Stitch specification.
"""

from __future__ import annotations

# --- Core CyberLife FUI Color Tokens ---
COLOR_BG = "#07090D"
COLOR_SURFACE_DIM = "#0A0D14"
COLOR_SURFACE = "#0E121A"
COLOR_SURFACE_CONTAINER = "#131924"

COLOR_PRIMARY = "#38BDF8"        # Ice-Cyan (Active AI, optics, neural links)
COLOR_PRIMARY_HOVER = "#7DD3FC"
COLOR_ON_PRIMARY = "#07090D"
COLOR_SECONDARY = "#F59E0B"      # Amber (Hardware load, thermal, alerts)
COLOR_SUCCESS = "#34D399"        # Emerald (Engaged, verified)
COLOR_ERROR = "#F87171"          # Coral (Interrupt, critical, cooldown)

COLOR_TEXT_PRIMARY = "#F0F6FC"
COLOR_TEXT_SECONDARY = "#94A3B8"
COLOR_TEXT_MUTED = "#8896AB"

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

FONT_DISPLAY = "'Space Grotesk', 'Bahnschrift', 'Segoe UI', sans-serif"
FONT_BODY = "'Inter', 'Segoe UI', sans-serif"
FONT_MONO = "'JetBrains Mono', 'Cascadia Mono', 'Consolas', monospace"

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
    background-color: rgba(7, 9, 13, 0.78);
    border: none;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
}}

/* Smoked Glass Panels */
QFrame#cardPanel, QFrame#sidebarPanel, QFrame#hudGlass {{
    background-color: rgba(14, 18, 26, 0.62);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 2px;
}}

/* Scrollbars */
QScrollBar:vertical {{
    border: none;
    background: transparent;
    width: 5px;
    margin: 4px 0px;
}}

QScrollBar::handle:vertical {{
    background: rgba(56, 189, 248, 0.25);
    min-height: 24px;
    border-radius: 2px;
}}

QScrollBar::handle:vertical:hover {{
    background: {COLOR_PRIMARY};
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    height: 0px;
    background: transparent;
}}

/* Tactical Pill & Action Buttons */
QPushButton {{
    font-family: {FONT_MONO};
    font-size: 11px;
    font-weight: 500;
    color: {COLOR_TEXT_SECONDARY};
    background-color: rgba(14, 18, 26, 0.58);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 4px;
    padding: 6px 12px;
}}

QPushButton:hover {{
    color: {COLOR_PRIMARY};
    background-color: rgba(56, 189, 248, 0.10);
    border: 1px solid rgba(56, 189, 248, 0.35);
}}

QPushButton:pressed {{
    background-color: rgba(56, 189, 248, 0.20);
}}

/* Header Navigation Pill Buttons */
QPushButton#navPill {{
    border-radius: 13px;
    padding: 4px 12px;
    font-size: 10px;
    letter-spacing: 1px;
}}

QPushButton#navPill:checked, QPushButton#visionToggleBtn:checked,
QPushButton#listenToggleBtn:checked {{
    color: {COLOR_PRIMARY};
    background-color: rgba(56, 189, 248, 0.15);
    border: 1px solid rgba(56, 189, 248, 0.55);
    font-weight: 600;
}}

QPushButton#visionToggleBtn, QPushButton#listenToggleBtn,
QPushButton#muteToggleBtn {{
    border-radius: 13px;
    padding: 4px 12px;
    font-size: 10px;
    letter-spacing: 0.8px;
}}

QPushButton#muteToggleBtn:checked {{
    color: {COLOR_ERROR};
    background-color: rgba(248, 113, 113, 0.14);
    border: 1px solid rgba(248, 113, 113, 0.45);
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
    color: rgba(255, 255, 255, 0.28);
    border: 1px solid rgba(255, 255, 255, 0.06);
}}

/* Floating Capsule Input Bar */
QFrame#inputCapsule {{
    background-color: rgba(14, 18, 26, 0.78);
    border: 1px solid rgba(255, 255, 255, 0.10);
    border-radius: 26px;
}}

QFrame#inputCapsule:focus-within {{
    border: 1px solid rgba(56, 189, 248, 0.55);
    background-color: rgba(14, 18, 26, 0.90);
}}

QTextEdit#chatInput {{
    background-color: transparent;
    color: {COLOR_TEXT_PRIMARY};
    font-family: {FONT_BODY};
    font-size: 13px;
    border: none;
    padding: 6px 4px;
    selection-background-color: {COLOR_PRIMARY};
    selection-color: {COLOR_ON_PRIMARY};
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
    letter-spacing: 1.5px;
}}

QToolTip {{
    background-color: {COLOR_SURFACE_CONTAINER};
    color: {COLOR_TEXT_PRIMARY};
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 4px;
    padding: 5px 9px;
    font-family: {FONT_MONO};
    font-size: 11px;
}}
"""
