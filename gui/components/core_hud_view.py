"""Core & Multimodal Tactical HUD View orchestrating Screens 1 & 2.

Reflects honest live ServiceStatus grey-out for Brain, Listen, Speak, and Vision
and uses current Split-Brain architecture labels (SQLite FTS5 + sqlite-vec,
qwen3.5:2b Local Clerk, Gemini Cloud Thinker).
"""

from __future__ import annotations

from typing import Any, Mapping

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QCursor
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from config_manager import config
from gui.components.chat_view import ChatView
from gui.components.dhatri_core_widget import DhatriCoreWidget
from gui.components.fui_widgets import (
    CircularGaugeWidget,
    HudGlassFrame,
    SegmentedMeterWidget,
    SparklineWidget,
)
from gui.components.vision_panel import VisionPanel
from gui.service_state import (
    ServiceStateInfo,
    ServiceStatus,
    coerce_service_status,
    service_accent_color,
    service_badge_text,
    service_is_online,
)
from gui.styles import (
    COLOR_BG,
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
from gui.telemetry import SystemTelemetrySnapshot


class CoreHudView(QWidget):
    """Switches smoothly between Hero Tactical Core (Screen 1) and Multimodal HUD (Screen 2)."""

    directive_triggered = pyqtSignal(str)
    face_matrix_requested = pyqtSignal()
    activate_vision_requested = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self._service_states: dict[str, ServiceStateInfo] = {
            "brain": ServiceStateInfo("brain", ServiceStatus.LOADING, "Initializing..."),
            "listen": ServiceStateInfo("listen", ServiceStatus.LOADING, "Initializing..."),
            "speak": ServiceStateInfo("speak", ServiceStatus.LOADING, "Preparing..."),
            "vision": ServiceStateInfo("vision", ServiceStatus.OFFLINE, "Stopped"),
        }

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 6)
        root.setSpacing(0)

        self.page_stack = QStackedWidget()
        root.addWidget(self.page_stack)

        self.chat_view = ChatView()
        self.vision_panel = VisionPanel()

        self.hero_page = self._build_hero_page()
        self.multimodal_page = self._build_multimodal_page()

        self.page_stack.addWidget(self.hero_page)        # Index 0: Screen 1
        self.page_stack.addWidget(self.multimodal_page)  # Index 1: Screen 2
        self.page_stack.setCurrentIndex(0)

        self.apply_service_states(self._service_states)

    # ------------------------------------------------------------------ #
    # Screen 1 — CyberLife Tactical Core (26% / 44% / 26%)
    # ------------------------------------------------------------------ #
    def _build_hero_page(self) -> QWidget:
        page = QWidget()
        grid = QHBoxLayout(page)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(16)

        left_rail = QWidget()
        l_lay = QVBoxLayout(left_rail)
        l_lay.setContentsMargins(0, 0, 0, 0)
        l_lay.setSpacing(12)
        l_lay.addStretch(1)
        l_lay.addWidget(self._build_memory_card())
        l_lay.addWidget(self._build_directives_card())
        l_lay.addStretch(1)
        grid.addWidget(left_rail, stretch=26)

        center_wrap = QWidget()
        c_lay = QVBoxLayout(center_wrap)
        c_lay.setContentsMargins(0, 0, 0, 0)
        c_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hero_core = DhatriCoreWidget(compact=False)
        self.hero_core.expression_changed.connect(self._sync_mood_from_hero)
        c_lay.addWidget(self.hero_core)
        grid.addWidget(center_wrap, stretch=44)

        right_rail = QWidget()
        r_lay = QVBoxLayout(right_rail)
        r_lay.setContentsMargins(0, 0, 0, 0)
        r_lay.setSpacing(12)
        r_lay.addStretch(1)
        r_lay.addWidget(self._build_subsystems_card())
        r_lay.addWidget(self._build_hardware_card())
        r_lay.addStretch(1)
        grid.addWidget(right_rail, stretch=26)

        return page

    def _build_card_header(
        self, title: str, tag: str, tag_color: str = COLOR_PRIMARY
    ) -> tuple[QWidget, QLabel]:
        wrap = QWidget()
        lay = QVBoxLayout(wrap)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        row = QHBoxLayout()
        t_lbl = QLabel(title.upper())
        t_lbl.setStyleSheet(
            f"font-family: {FONT_DISPLAY}; font-size: 12px; font-weight: 600; "
            f"letter-spacing: 1.8px; color: {COLOR_TEXT_PRIMARY};"
        )
        row.addWidget(t_lbl)
        row.addStretch(1)

        tag_lbl = QLabel(tag)
        tag_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.2px; color: {tag_color};"
        )
        row.addWidget(tag_lbl)
        lay.addLayout(row)

        div = QFrame()
        div.setFixedHeight(1)
        div.setStyleSheet("background: rgba(255, 255, 255, 0.08); border: none;")
        lay.addWidget(div)
        return wrap, tag_lbl

    def _build_memory_card(self) -> HudGlassFrame:
        self.memory_card = HudGlassFrame(corner_color=COLOR_PRIMARY, corner_alpha=185, corner_size=9)
        lay = QVBoxLayout(self.memory_card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(9)

        hdr, _ = self._build_card_header("Memory & Context", "SQLITE_VEC")
        lay.addWidget(hdr)

        self.mem_vectors_lbl = self._add_kv_row(lay, "Stored Memories", "0 items", COLOR_PRIMARY)
        self.mem_identity_lbl = self._add_kv_row(lay, "Active Identity", "Initializing...", COLOR_TEXT_MUTED)
        self.mem_seal_lbl = self._add_kv_row(lay, "Privacy Seal", "LOCAL", COLOR_PRIMARY, badge=True)

        ctx_top = QHBoxLayout()
        c_title = QLabel("CONTEXT WINDOW")
        c_title.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1px; color: {COLOR_TEXT_MUTED};"
        )
        ctx_top.addWidget(c_title)
        ctx_top.addStretch(1)
        self.mem_ctx_pct_lbl = QLabel("0%")
        self.mem_ctx_pct_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_PRIMARY}; font-weight: 600;"
        )
        ctx_top.addWidget(self.mem_ctx_pct_lbl)
        lay.addLayout(ctx_top)

        self.mem_ctx_meter = SegmentedMeterWidget(segments=12, fill_color=COLOR_PRIMARY, bar_height=6)
        lay.addWidget(self.mem_ctx_meter)
        return self.memory_card

    def _add_kv_row(
        self,
        parent_lay: QVBoxLayout,
        key: str,
        value: str,
        val_color: str,
        badge: bool = False,
    ) -> QLabel:
        row = QHBoxLayout()
        k_lbl = QLabel(key)
        k_lbl.setStyleSheet(f"font-size: 12px; color: {COLOR_TEXT_SECONDARY};")
        row.addWidget(k_lbl)
        row.addStretch(1)

        v_lbl = QLabel(value)
        if badge:
            v_lbl.setStyleSheet(
                f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1px; "
                f"color: {val_color}; border: 1px solid rgba(56, 189, 248, 0.45); "
                f"background: rgba(56, 189, 248, 0.12); padding: 1px 7px; border-radius: 2px;"
            )
        else:
            v_lbl.setStyleSheet(
                f"font-family: {FONT_MONO}; font-size: 11px; letter-spacing: 0.6px; color: {val_color};"
            )
        row.addWidget(v_lbl)
        parent_lay.addLayout(row)
        return v_lbl

    def _build_directives_card(self) -> HudGlassFrame:
        card = HudGlassFrame(corner_color="#FFFFFF", corner_alpha=100, corner_size=9)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(7)

        hdr, _ = self._build_card_header("Quick Directives", "CMD_04", COLOR_TEXT_MUTED)
        lay.addWidget(hdr)

        directives = [
            ("Analyze current optic frame", "vision_query", "Starts Vision if offline and describes frame"),
            ("Run voice persona baseline", "Introduce yourself and demonstrate your capabilities", "Ask Dhatri for a brief spoken intro"),
            ("Query SQLite memory logs", "What memories or preferences have we stored recently?", "Recall local facts & active reminders"),
            ("Verify Face Identity Matrix", "open_faces", "Open SCRFD / ArcFace enrollment bay"),
        ]
        for label, action, tip in directives:
            btn = QPushButton()
            btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            btn.setToolTip(tip)
            btn.setStyleSheet(
                f"QPushButton {{ background: rgba(255, 255, 255, 0.03); "
                f"border: 1px solid rgba(255, 255, 255, 0.06); border-radius: 2px; "
                f"padding: 7px 10px; text-align: left; font-size: 12px; color: {COLOR_TEXT_PRIMARY}; }}"
                f"QPushButton:hover {{ background: rgba(56, 189, 248, 0.10); "
                f"border: 1px solid rgba(56, 189, 248, 0.35); color: {COLOR_PRIMARY}; }}"
            )
            btn_lay = QHBoxLayout(btn)
            btn_lay.setContentsMargins(2, 0, 2, 0)
            txt_lbl = QLabel(label)
            txt_lbl.setStyleSheet("background: transparent; font-size: 12px; border: none;")
            txt_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            btn_lay.addWidget(txt_lbl)
            btn_lay.addStretch(1)
            arrow = QLabel("›")
            arrow.setStyleSheet(
                f"background: transparent; font-family: {FONT_MONO}; font-size: 13px; "
                f"color: {COLOR_TEXT_MUTED}; border: none;"
            )
            arrow.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            btn_lay.addWidget(arrow)
            btn.setFixedHeight(34)

            if action == "open_faces":
                btn.clicked.connect(self.face_matrix_requested.emit)
            elif action == "vision_query":
                btn.clicked.connect(self._trigger_vision_directive)
            else:
                btn.clicked.connect(lambda _=False, p=action: self.directive_triggered.emit(p))
            lay.addWidget(btn)
        return card

    def _trigger_vision_directive(self) -> None:
        self.activate_vision_requested.emit()
        self.directive_triggered.emit("What can you see right now?")

    def _build_subsystems_card(self) -> HudGlassFrame:
        self.subsystems_card = HudGlassFrame(corner_color=COLOR_PRIMARY, corner_alpha=185, corner_size=9)
        lay = QVBoxLayout(self.subsystems_card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(5)

        hdr, self.sub_count_lbl = self._build_card_header("Active Subsystems", "0 / 4", COLOR_OFFLINE)
        lay.addWidget(hdr)

        self._sub_rows: dict[str, tuple[QLabel, QLabel, QLabel, SparklineWidget]] = {}
        rows = [
            ("brain", "qwen3.5:2b Clerk"),
            ("listen", "Wake + Whisper STT"),
            ("speak", "OpenVoice V2 / MeloTTS"),
            ("vision", "YOLOE-26 + ArcFace"),
        ]
        for idx, (key, title) in enumerate(rows):
            if idx > 0:
                sep = QFrame()
                sep.setFixedHeight(1)
                sep.setStyleSheet("background: rgba(255, 255, 255, 0.06); border: none;")
                lay.addWidget(sep)

            row = QHBoxLayout()
            row.setContentsMargins(0, 4, 0, 4)
            row.setSpacing(6)
            dot = QLabel("◌")
            dot.setFixedWidth(12)
            dot.setStyleSheet(f"color: {COLOR_OFFLINE}; font-size: 9px;")
            row.addWidget(dot)

            lbl = QLabel(title)
            lbl.setStyleSheet(f"font-size: 11px; color: {COLOR_OFFLINE};")
            row.addWidget(lbl, stretch=1)

            badge = QLabel("INIT")
            badge.setFixedWidth(52)
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setStyleSheet(
                f"font-family: {FONT_MONO}; font-size: 9px; color: {COLOR_OFFLINE}; "
                f"border: 1px solid rgba(148, 163, 184, 0.20); border-radius: 2px; padding: 1px 2px;"
            )
            row.addWidget(badge)

            spark = SparklineWidget(color=COLOR_OFFLINE)
            row.addWidget(spark)
            lay.addLayout(row)
            self._sub_rows[key] = (dot, lbl, badge, spark)

        return self.subsystems_card

    def _build_hardware_card(self) -> HudGlassFrame:
        card = HudGlassFrame(corner_color=COLOR_SECONDARY, corner_alpha=185, corner_size=9)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)

        hdr, self.hw_tag_lbl = self._build_card_header("Hardware Telemetry", "PROBING...", COLOR_SECONDARY)
        lay.addWidget(hdr)

        gauges_row = QHBoxLayout()
        gauges_row.setSpacing(6)
        self.vram_gauge = CircularGaugeWidget("VRAM", "--%", 0.0, COLOR_OFFLINE)
        self.temp_gauge = CircularGaugeWidget("TEMP", "--°C", 0.0, COLOR_OFFLINE)
        self.load_gauge = CircularGaugeWidget("LOAD", "--%", 0.0, COLOR_OFFLINE)
        gauges_row.addWidget(self.vram_gauge, stretch=1)
        gauges_row.addWidget(self.temp_gauge, stretch=1)
        gauges_row.addWidget(self.load_gauge, stretch=1)
        lay.addLayout(gauges_row)
        return card

    # ------------------------------------------------------------------ #
    # Screen 2 — Asymmetric Multimodal HUD (37% / 26% / 37%)
    # ------------------------------------------------------------------ #
    def _build_multimodal_page(self) -> QWidget:
        page = QWidget()
        grid = QHBoxLayout(page)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(14)

        grid.addWidget(self.chat_view, stretch=37)

        center_wrap = QWidget()
        c_lay = QVBoxLayout(center_wrap)
        c_lay.setContentsMargins(0, 0, 0, 0)
        c_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.compact_core = DhatriCoreWidget(compact=True)
        self.compact_core.expression_changed.connect(self._sync_mood_from_compact)
        c_lay.addWidget(self.compact_core)
        grid.addWidget(center_wrap, stretch=26)

        self.right_stack = QStackedWidget()
        self.right_stack.addWidget(self._build_optic_standby_card())  # 0: Vision OFF
        self.right_stack.addWidget(self.vision_panel)                 # 1: Vision ON / Loading
        grid.addWidget(self.right_stack, stretch=37)

        return page

    def _build_optic_standby_card(self) -> HudGlassFrame:
        self.standby_card = HudGlassFrame(
            corner_color=COLOR_OFFLINE, corner_alpha=135, corner_size=9, bg_alpha=110
        )
        lay = QVBoxLayout(self.standby_card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(10)

        hdr, self.standby_badge_lbl = self._build_card_header(
            "Optic Sensor Array", "OFFLINE", COLOR_OFFLINE
        )
        lay.addWidget(hdr)

        view_box = QFrame()
        view_box.setObjectName("opticStandbyBox")
        view_box.setStyleSheet(
            f"QFrame#opticStandbyBox {{ background: {COLOR_BG}; "
            f"border: 1px solid rgba(148, 163, 184, 0.14); border-radius: 2px; }}"
        )
        view_box.setMinimumHeight(195)
        vb_lay = QVBoxLayout(view_box)
        vb_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        vb_lay.setSpacing(10)

        lbl = QLabel("OPTIC FEED DISENGAGED")
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 11px; letter-spacing: 2px; "
            f"color: {COLOR_OFFLINE}; border: none;"
        )
        vb_lay.addWidget(lbl)

        sub = QLabel("YOLOE-26 Open-Vocab + SCRFD-10GF + ArcFace standing by.")
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setWordWrap(True)
        sub.setStyleSheet(
            f"font-size: 12px; color: {COLOR_TEXT_SECONDARY}; padding: 0px 18px; border: none;"
        )
        vb_lay.addWidget(sub)

        btn_row = QHBoxLayout()
        btn_row.setAlignment(Qt.AlignmentFlag.AlignCenter)
        btn_row.setSpacing(8)

        enable_btn = QPushButton("ACTIVATE OPTICS")
        enable_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        enable_btn.setStyleSheet(
            f"QPushButton {{ background: {COLOR_PRIMARY}; color: {COLOR_ON_PRIMARY}; "
            f"border: none; border-radius: 2px; padding: 7px 14px; "
            f"font-family: {FONT_MONO}; font-size: 10px; font-weight: 700; letter-spacing: 1px; }}"
            f"QPushButton:hover {{ background: {COLOR_PRIMARY_HOVER}; }}"
        )
        enable_btn.clicked.connect(self.activate_vision_requested.emit)
        btn_row.addWidget(enable_btn)

        faces_btn = QPushButton("FACES")
        faces_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        faces_btn.clicked.connect(self.face_matrix_requested.emit)
        btn_row.addWidget(faces_btn)

        vb_lay.addLayout(btn_row)
        lay.addWidget(view_box, stretch=1)

        self.standby_hw_lbl = QLabel("HARDWARE // PROBING...")
        self.standby_hw_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_OFFLINE}; letter-spacing: 0.8px;"
        )
        lay.addWidget(self.standby_hw_lbl)

        self.standby_brain_lbl = QLabel("BRAIN // INITIALIZING...")
        self.standby_brain_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_OFFLINE}; letter-spacing: 0.8px;"
        )
        lay.addWidget(self.standby_brain_lbl)

        self.standby_listen_lbl = QLabel("AUDIO // INITIALIZING...")
        self.standby_listen_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_OFFLINE}; letter-spacing: 0.8px;"
        )
        lay.addWidget(self.standby_listen_lbl)

        return self.standby_card

    # ------------------------------------------------------------------ #
    # Mode & State Synchronization
    # ------------------------------------------------------------------ #
    def _sync_mood_from_hero(self, expr: str) -> None:
        self.compact_core.set_expression(expr)

    def _sync_mood_from_compact(self, expr: str) -> None:
        self.hero_core.set_expression(expr)

    def sync_mode(self, has_messages: bool, vision_active: bool) -> bool:
        multimodal = bool(has_messages or vision_active)
        self.page_stack.setCurrentIndex(1 if multimodal else 0)
        self.right_stack.setCurrentIndex(1 if vision_active else 0)
        return multimodal

    def apply_service_states(self, states: Mapping[str, ServiceStateInfo]) -> None:
        """Apply crisp grey-out / loading / online styling across all subsystem rows."""
        self._service_states.update(states)
        online_cnt = 0
        for key, (dot, lbl, badge, spark) in self._sub_rows.items():
            info = self._service_states.get(key, ServiceStateInfo(key, ServiceStatus.OFFLINE, ""))
            st = coerce_service_status(info.status)
            is_on = service_is_online(st)
            if is_on:
                online_cnt += 1
            col = service_accent_color(st, online_color=COLOR_SUCCESS if key == "speak" else COLOR_PRIMARY)
            glyph = "●" if is_on else ("◐" if st is ServiceStatus.LOADING else ("!" if st is ServiceStatus.ERROR else "◌"))
            dot.setText(glyph)
            dot.setStyleSheet(f"color: {col}; font-size: 9px;")
            lbl.setStyleSheet(
                f"font-size: 11px; color: {COLOR_TEXT_PRIMARY if is_on else COLOR_TEXT_MUTED if st in (ServiceStatus.LOADING, ServiceStatus.DEGRADED) else COLOR_OFFLINE};"
            )
            badge.setText(service_badge_text(st))
            badge.setStyleSheet(
                f"font-family: {FONT_MONO}; font-size: 9px; color: {col}; "
                f"border: 1px solid {col}; border-radius: 2px; padding: 1px 2px;"
            )
            row_tip = f"{key.upper()}: {service_badge_text(st)}"
            if info.detail:
                row_tip += f" — {info.detail}"
            lbl.setToolTip(row_tip)
            badge.setToolTip(row_tip)
            if not is_on:
                spark.set_flat_muted(col if st in (ServiceStatus.LOADING, ServiceStatus.ERROR) else COLOR_OFFLINE)

        self.sub_count_lbl.setText(f"{online_cnt} / 4")
        cnt_col = COLOR_PRIMARY if online_cnt == 4 else (COLOR_SECONDARY if online_cnt > 0 else COLOR_OFFLINE)
        self.sub_count_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.2px; color: {cnt_col};"
        )
        self.subsystems_card.set_visual_state(
            ServiceStatus.ONLINE if online_cnt > 0 else ServiceStatus.OFFLINE
        )

        b_st = self._service_states["brain"].status
        self.memory_card.set_visual_state(b_st)

        v_info = self._service_states["vision"]
        self.vision_panel.set_service_state(v_info.status, v_info.detail)
        self.standby_badge_lbl.setText(service_badge_text(v_info.status))
        self.standby_badge_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.2px; "
            f"color: {service_accent_color(v_info.status)};"
        )
        self.standby_card.set_visual_state(v_info.status)

    def update_ai_state(self, state: str, detail: str = "") -> None:
        self.hero_core.update_ai_state(state, detail)
        self.compact_core.update_ai_state(state, detail)

    def update_rms(self, rms: float) -> None:
        self.hero_core.update_rms(rms)
        self.compact_core.update_rms(rms)

    def set_live_subtitle(self, text: str) -> None:
        self.compact_core.set_live_subtitle(text)

    def update_telemetry(
        self,
        hw: SystemTelemetrySnapshot,
        brain_diag: Mapping[str, Any],
        listen_diag: Mapping[str, Any],
        speak_diag: Mapping[str, Any],
        vision_diag: Mapping[str, Any],
        vision_broadcast: Mapping[str, Any],
        listen_state: str,
        ai_busy: bool,
        service_states: Mapping[str, ServiceStateInfo] | None = None,
    ) -> None:
        """Push cached hardware and microservice telemetry into Hero & Multimodal widgets."""
        if service_states is not None:
            self.apply_service_states(service_states)

        # 1. Hardware gauges
        if hw.cuda_available and hw.vram_total_gb > 0:
            self.hw_tag_lbl.setText(f"{hw.gpu_name} · {hw.vram_total_gb:.0f}GB")
            self.vram_gauge.set_reading(f"{hw.vram_percent:.0f}%", hw.vram_percent / 100.0, COLOR_SECONDARY)
            if hw.gpu_temp_c is not None:
                self.temp_gauge.set_reading(f"{hw.gpu_temp_c}°C", min(1.0, hw.gpu_temp_c / 95.0), COLOR_SECONDARY)
            else:
                self.temp_gauge.set_reading("N/A", 0.0, COLOR_OFFLINE)
            self.load_gauge.set_reading(f"{hw.gpu_load_percent:.0f}%", hw.gpu_load_percent / 100.0, COLOR_SECONDARY)
            self.standby_hw_lbl.setText(
                f"{hw.gpu_name} // VRAM {hw.vram_used_gb:.1f}/{hw.vram_total_gb:.1f} GB ({hw.vram_percent:.0f}%)"
            )
            self.standby_hw_lbl.setStyleSheet(
                f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_SECONDARY}; letter-spacing: 0.8px;"
            )
        elif hw.ram_total_gb > 0:
            self.hw_tag_lbl.setText("CPU MODE")
            self.vram_gauge.set_reading("CPU", 0.0, COLOR_OFFLINE)
            self.temp_gauge.set_reading("N/A", 0.0, COLOR_OFFLINE)
            self.load_gauge.set_reading(f"{hw.ram_percent:.0f}%", hw.ram_percent / 100.0, COLOR_PRIMARY)
            self.standby_hw_lbl.setText(f"RAM // {hw.ram_used_gb:.1f}/{hw.ram_total_gb:.1f} GB")
            self.standby_hw_lbl.setStyleSheet(
                f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_PRIMARY}; letter-spacing: 0.8px;"
            )
        else:
            self.hw_tag_lbl.setText("PROBING...")

        # 2. Memory & Context (SQLite FTS5 + sqlite-vec)
        mem_stats = brain_diag.get("memory_stats", {}) or {}
        epi_cnt = int(mem_stats.get("episodic_memory_count", 0) or 0)
        win_turns = int(mem_stats.get("conversation_window_size", 0) or 0)
        max_turns = max(1, int(config.get("brain", "max_conversation_turns", 10) or 10))
        ctx_ratio = min(1.0, win_turns / max(1.0, float(max_turns * 2)))
        self.mem_vectors_lbl.setText(f"{epi_cnt} items")
        self.mem_ctx_pct_lbl.setText(f"{int(round(ctx_ratio * 100))}%")
        self.mem_ctx_meter.set_value(ctx_ratio, COLOR_PRIMARY if self._service_states["brain"].status is ServiceStatus.ONLINE else COLOR_OFFLINE)

        mg = brain_diag.get("master_guard") or {}
        if mg:
            active_identity = str(mg.get("active_label") or "Locked")
            queued_cnt = int(mg.get("queued_reminders_count", 0) or 0)
            is_auth = bool(mg.get("is_master_authorized", False))
            display_identity = (
                f"{active_identity} · {queued_cnt} queued"
                if (not is_auth and queued_cnt > 0)
                else active_identity
            )
            id_color = COLOR_SECONDARY if (mg.get("room_override_active") or not is_auth) else COLOR_SUCCESS
            self.mem_identity_lbl.setText(display_identity)
            self.mem_identity_lbl.setStyleSheet(
                f"font-family: {FONT_MONO}; font-size: 11px; font-weight: 600; color: {id_color};"
            )
            self.chat_view.set_active_user_label(active_identity)
        else:
            faces = vision_broadcast.get("recognized_faces") or []
            active_identity = str(faces[0]) if faces else "Local User"
            self.mem_identity_lbl.setText(active_identity)
            self.chat_view.set_active_user_label(active_identity if faces else "USER")

        offline = bool(brain_diag.get("offline_mode", config.get("brain", "offline_mode", False)))
        cloud_ok = bool(brain_diag.get("cloud_configured", False))
        seal_text = "AIR-GAP" if offline else ("SPLIT-BRAIN" if cloud_ok else "LOCAL ONLY")
        self.mem_seal_lbl.setText(seal_text)

        # 3. Live sparklines strictly when ONLINE (flat dashed when offline/loading/muted)
        b_st = self._service_states["brain"].status
        b_model = str(brain_diag.get("model") or "qwen3.5:2b")
        _, b_lbl, _, b_spark = self._sub_rows["brain"]
        b_lbl.setText(b_model if b_model != "Initializing..." else "Local Clerk")
        b_col = service_accent_color(b_st)
        if b_st is ServiceStatus.ONLINE:
            b_spark.push_sample(0.85 if ai_busy else 0.42, b_col)
        else:
            b_spark.set_flat_muted(b_col if b_st in (ServiceStatus.LOADING, ServiceStatus.ERROR) else COLOR_OFFLINE)
        self.standby_brain_lbl.setText(f"BRAIN // {b_model.upper()} ({service_badge_text(b_st)})")
        self.standby_brain_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; color: {b_col}; letter-spacing: 0.8px;"
        )

        l_st = self._service_states["listen"].status
        l_state_u = (listen_state or "STANDBY").upper()
        _, l_lbl, _, l_spark = self._sub_rows["listen"]
        stt_model = str(listen_diag.get("stt_model") or config.get("audio", "stt_profile", "auto"))
        stt_dev = str(listen_diag.get("stt_device") or "auto").upper()
        stt_langs = str(
            listen_diag.get("stt_languages")
            or ",".join(config.get("audio", "stt_languages", ["en", "te"]) or ["en", "te"])
        ).upper()
        l_lbl.setText(f"{stt_model} ({stt_dev}) [{stt_langs}]")
        noise_rms = float(listen_diag.get("ambient_noise_floor_rms") or 0.0)
        l_col = service_accent_color(l_st)
        if l_st is ServiceStatus.ONLINE:
            l_spark.push_sample(min(1.0, max(0.16, noise_rms / 450.0)), l_col)
        else:
            l_spark.set_flat_muted(l_col if l_st in (ServiceStatus.LOADING, ServiceStatus.ERROR) else COLOR_OFFLINE)
        self.standby_listen_lbl.setText(
            f"AUDIO // {l_state_u} · {stt_model.upper()} [{stt_langs}]"
        )
        self.standby_listen_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; color: {l_col}; letter-spacing: 0.8px;"
        )

        s_st = self._service_states["speak"].status
        _, _, _, s_spark = self._sub_rows["speak"]
        s_col = service_accent_color(s_st, online_color=COLOR_SUCCESS)
        if s_st is ServiceStatus.ONLINE:
            s_lat = float(speak_diag.get("last_latency_ms") or 110.0)
            s_spark.push_sample(min(1.0, max(0.25, s_lat / 400.0)), s_col)
        else:
            s_spark.set_flat_muted(s_col if s_st in (ServiceStatus.LOADING, ServiceStatus.ERROR) else COLOR_OFFLINE)

        v_st = self._service_states["vision"].status
        v_model = str(vision_diag.get("yolo_model") or config.get("vision", "yolo_model", "yoloe-26m-seg.pt"))
        v_short = v_model.replace(".pt", "").upper()
        _, v_lbl, _, v_spark = self._sub_rows["vision"]
        v_lbl.setText(f"{v_short} + ArcFace")
        v_col = service_accent_color(v_st)
        if v_st is ServiceStatus.ONLINE:
            v_inf = float(vision_diag.get("inference_ms") or 0.0)
            v_spark.push_sample(min(1.0, max(0.22, v_inf / 60.0)), v_col)
        else:
            v_spark.set_flat_muted(v_col if v_st in (ServiceStatus.LOADING, ServiceStatus.ERROR) else COLOR_OFFLINE)

        # 4. Vision panel live telemetry
        self.vision_panel.update_live_telemetry(
            vision_diag,
            vision_broadcast,
            hw.gpu_name,
            hw.vram_used_gb,
            hw.vram_total_gb,
            hw.vram_percent,
        )
