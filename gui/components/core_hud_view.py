"""Core & Multimodal Tactical HUD View orchestrating Stitch Screens 1 & 2."""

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
from gui.styles import (
    COLOR_BG,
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

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 10, 18, 6)
        root.setSpacing(0)

        self.page_stack = QStackedWidget()
        root.addWidget(self.page_stack)

        # Shared primary components for Screen 2
        self.chat_view = ChatView()
        self.vision_panel = VisionPanel()

        self.hero_page = self._build_hero_page()
        self.multimodal_page = self._build_multimodal_page()

        self.page_stack.addWidget(self.hero_page)        # Index 0: Screen 1
        self.page_stack.addWidget(self.multimodal_page)  # Index 1: Screen 2
        self.page_stack.setCurrentIndex(0)

    # ------------------------------------------------------------------ #
    # Screen 1 — CyberLife Tactical Core (25% / 45% / 25%)
    # ------------------------------------------------------------------ #
    def _build_hero_page(self) -> QWidget:
        page = QWidget()
        grid = QHBoxLayout(page)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(20)

        # Left Floating Rail (25%)
        left_rail = QWidget()
        l_lay = QVBoxLayout(left_rail)
        l_lay.setContentsMargins(0, 0, 0, 0)
        l_lay.setSpacing(14)
        l_lay.addStretch(1)
        l_lay.addWidget(self._build_memory_card())
        l_lay.addWidget(self._build_directives_card())
        l_lay.addStretch(1)
        grid.addWidget(left_rail, stretch=25)

        # Centerpiece (45%)
        center_wrap = QWidget()
        c_lay = QVBoxLayout(center_wrap)
        c_lay.setContentsMargins(0, 0, 0, 0)
        c_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hero_core = DhatriCoreWidget(compact=False)
        self.hero_core.expression_changed.connect(self._sync_mood_from_hero)
        c_lay.addWidget(self.hero_core)
        grid.addWidget(center_wrap, stretch=45)

        # Right Floating Rail (25%)
        right_rail = QWidget()
        r_lay = QVBoxLayout(right_rail)
        r_lay.setContentsMargins(0, 0, 0, 0)
        r_lay.setSpacing(14)
        r_lay.addStretch(1)
        r_lay.addWidget(self._build_subsystems_card())
        r_lay.addWidget(self._build_hardware_card())
        r_lay.addStretch(1)
        grid.addWidget(right_rail, stretch=25)

        return page

    def _build_card_header(self, title: str, tag: str, tag_color: str = COLOR_PRIMARY) -> tuple[QWidget, QLabel]:
        wrap = QWidget()
        lay = QVBoxLayout(wrap)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        row = QHBoxLayout()
        t_lbl = QLabel(title.upper())
        t_lbl.setStyleSheet(
            f"font-family: {FONT_DISPLAY}; font-size: 12px; font-weight: 600; "
            f"letter-spacing: 2px; color: {COLOR_TEXT_PRIMARY};"
        )
        row.addWidget(t_lbl)
        row.addStretch(1)

        tag_lbl = QLabel(tag)
        tag_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; letter-spacing: 1.5px; color: {tag_color};"
        )
        row.addWidget(tag_lbl)
        lay.addLayout(row)

        div = QFrame()
        div.setFixedHeight(1)
        div.setStyleSheet("background: rgba(255, 255, 255, 0.08); border: none;")
        lay.addWidget(div)
        return wrap, tag_lbl

    def _build_memory_card(self) -> HudGlassFrame:
        card = HudGlassFrame(corner_color=COLOR_PRIMARY, corner_alpha=185, corner_size=9)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        hdr, _ = self._build_card_header("Memory & Context", "CHROMA_DB")
        lay.addWidget(hdr)

        self.mem_vectors_lbl = self._add_kv_row(lay, "Episodic Vectors", "0 items", COLOR_PRIMARY)
        self.mem_identity_lbl = self._add_kv_row(lay, "Active Identity", "Local User", COLOR_TEXT_PRIMARY)
        self.mem_seal_lbl = self._add_kv_row(lay, "Air-Gap Seal", "ONLINE", COLOR_PRIMARY, badge=True)

        # Context window 12-segment progress meter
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
        return card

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
                f"background: rgba(56, 189, 248, 0.12); padding: 1px 7px;"
            )
        else:
            v_lbl.setStyleSheet(
                f"font-family: {FONT_MONO}; font-size: 11px; letter-spacing: 0.8px; color: {val_color};"
            )
        row.addWidget(v_lbl)
        parent_lay.addLayout(row)
        return v_lbl

    def _build_directives_card(self) -> HudGlassFrame:
        card = HudGlassFrame(corner_color="#FFFFFF", corner_alpha=100, corner_size=9)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(8)

        hdr, _ = self._build_card_header("Quick Directives", "CMD_04", COLOR_TEXT_MUTED)
        lay.addWidget(hdr)

        directives = [
            ("Analyze current optic frame", "vision_query"),
            ("Run voice persona baseline", "Introduce yourself and demonstrate your capabilities"),
            ("Query ChromaDB episodic logs", "What memories or preferences have we stored recently?"),
            ("Verify Face Identity Matrix", "open_faces"),
        ]
        for label, action in directives:
            btn = QPushButton()
            btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
            btn.setStyleSheet(
                f"QPushButton {{ background: rgba(255, 255, 255, 0.03); "
                f"border: 1px solid rgba(255, 255, 255, 0.06); border-radius: 2px; "
                f"padding: 8px 12px; text-align: left; font-size: 12px; color: {COLOR_TEXT_PRIMARY}; }}"
                f"QPushButton:hover {{ background: rgba(56, 189, 248, 0.10); "
                f"border: 1px solid rgba(56, 189, 248, 0.35); color: {COLOR_PRIMARY}; }}"
            )
            btn_lay = QHBoxLayout(btn)
            btn_lay.setContentsMargins(0, 0, 0, 0)
            txt_lbl = QLabel(label)
            txt_lbl.setStyleSheet("background: transparent; font-size: 12px;")
            txt_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            btn_lay.addWidget(txt_lbl)
            btn_lay.addStretch(1)
            arrow = QLabel("›")
            arrow.setStyleSheet(
                f"background: transparent; font-family: {FONT_MONO}; font-size: 13px; color: {COLOR_TEXT_MUTED};"
            )
            arrow.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            btn_lay.addWidget(arrow)
            btn.setFixedHeight(36)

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
        card = HudGlassFrame(corner_color=COLOR_PRIMARY, corner_alpha=185, corner_size=9)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(6)

        hdr, self.sub_count_lbl = self._build_card_header("Active Subsystems", "4 / 4")
        lay.addWidget(hdr)

        self._sub_rows: dict[str, tuple[QLabel, QLabel, SparklineWidget]] = {}
        rows = [
            ("brain", "Qwen2.5", COLOR_PRIMARY, (0.25, 0.35, 0.28, 0.70, 0.55, 0.85, 0.62)),
            ("listen", "Faster-Whisper + Wake", COLOR_PRIMARY, (0.45, 0.45, 0.80, 0.35, 0.68, 0.48, 0.52)),
            ("speak", "OpenVoice V2 / MeloTTS", COLOR_PRIMARY, (0.32, 0.32, 0.62, 0.34, 0.72, 0.44, 0.50)),
            ("vision", "YOLOE-26 + ArcFace", COLOR_SECONDARY, (0.20, 0.22, 0.35, 0.20, 0.28, 0.22, 0.25)),
        ]
        for idx, (key, title, col, seed) in enumerate(rows):
            if idx > 0:
                sep = QFrame()
                sep.setFixedHeight(1)
                sep.setStyleSheet("background: rgba(255, 255, 255, 0.06); border: none;")
                lay.addWidget(sep)

            row = QHBoxLayout()
            row.setContentsMargins(0, 4, 0, 4)
            dot = QLabel("●")
            dot.setStyleSheet(f"color: {col}; font-size: 8px;")
            row.addWidget(dot)

            lbl = QLabel(title)
            lbl.setStyleSheet(f"font-size: 12px; color: {COLOR_TEXT_PRIMARY};")
            row.addWidget(lbl, stretch=1)

            spark = SparklineWidget(seed, col)
            row.addWidget(spark)
            lay.addLayout(row)
            self._sub_rows[key] = (dot, lbl, spark)

        return card

    def _build_hardware_card(self) -> HudGlassFrame:
        card = HudGlassFrame(corner_color=COLOR_SECONDARY, corner_alpha=185, corner_size=9)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        hdr, self.hw_tag_lbl = self._build_card_header("Hardware Telemetry", "CUDA PROBE", COLOR_SECONDARY)
        lay.addWidget(hdr)

        gauges_row = QHBoxLayout()
        gauges_row.setSpacing(8)
        self.vram_gauge = CircularGaugeWidget("VRAM", "--%", 0.0, COLOR_SECONDARY)
        self.temp_gauge = CircularGaugeWidget("TEMP", "--°C", 0.0, COLOR_SECONDARY)
        self.load_gauge = CircularGaugeWidget("LOAD", "--%", 0.0, COLOR_SECONDARY)
        gauges_row.addWidget(self.vram_gauge, stretch=1)
        gauges_row.addWidget(self.temp_gauge, stretch=1)
        gauges_row.addWidget(self.load_gauge, stretch=1)
        lay.addLayout(gauges_row)
        return card

    # ------------------------------------------------------------------ #
    # Screen 2 — Asymmetric Multimodal HUD (38% / 26% / 36%)
    # ------------------------------------------------------------------ #
    def _build_multimodal_page(self) -> QWidget:
        page = QWidget()
        grid = QHBoxLayout(page)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(18)

        # Left Column (38%): Dialogue Stream
        grid.addWidget(self.chat_view, stretch=38)

        # Center Stage (26%): Compact Chibi + Waveform + Cinematic Subtitle + Mood Pills
        center_wrap = QWidget()
        c_lay = QVBoxLayout(center_wrap)
        c_lay.setContentsMargins(0, 0, 0, 0)
        c_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.compact_core = DhatriCoreWidget(compact=True)
        self.compact_core.expression_changed.connect(self._sync_mood_from_compact)
        c_lay.addWidget(self.compact_core)
        grid.addWidget(center_wrap, stretch=26)

        # Right Column (36%): Stacked between Live Vision HUD and Optic Standby Deck
        self.right_stack = QStackedWidget()
        self.right_stack.addWidget(self._build_optic_standby_card())  # 0: Vision OFF
        self.right_stack.addWidget(self.vision_panel)                 # 1: Vision ON
        grid.addWidget(self.right_stack, stretch=36)

        return page

    def _build_optic_standby_card(self) -> HudGlassFrame:
        card = HudGlassFrame(corner_color=COLOR_PRIMARY, corner_alpha=160, corner_size=9, bg_alpha=145)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(12)

        hdr, _ = self._build_card_header("Optic Sensor Array", "STANDBY", COLOR_TEXT_MUTED)
        lay.addWidget(hdr)

        # Standby viewfinder placeholder
        view_box = QFrame()
        view_box.setStyleSheet(
            f"QFrame {{ background: {COLOR_BG}; border: 1px solid rgba(255, 255, 255, 0.08); }}"
        )
        view_box.setMinimumHeight(195)
        vb_lay = QVBoxLayout(view_box)
        vb_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        vb_lay.setSpacing(10)

        lbl = QLabel("OPTIC FEED DISENGAGED")
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 11px; letter-spacing: 2px; color: {COLOR_TEXT_MUTED};"
        )
        vb_lay.addWidget(lbl)

        sub = QLabel("YOLOE-26 Open-Vocab + SCRFD-10GF + ArcFace-R50 standing by.")
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setWordWrap(True)
        sub.setStyleSheet(f"font-size: 12px; color: {COLOR_TEXT_SECONDARY}; padding: 0px 18px;")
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

        faces_btn = QPushButton("BIOMETRIC FACES")
        faces_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        faces_btn.clicked.connect(self.face_matrix_requested.emit)
        btn_row.addWidget(faces_btn)

        vb_lay.addLayout(btn_row)
        lay.addWidget(view_box, stretch=1)

        # Compact runtime telemetry strip inside standby panel
        self.standby_hw_lbl = QLabel("HARDWARE // SAMPLING...")
        self.standby_hw_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_SECONDARY}; letter-spacing: 1px;"
        )
        lay.addWidget(self.standby_hw_lbl)

        self.standby_brain_lbl = QLabel("BRAIN // OLLAMA STANDBY")
        self.standby_brain_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_PRIMARY}; letter-spacing: 1px;"
        )
        lay.addWidget(self.standby_brain_lbl)

        self.standby_listen_lbl = QLabel("AUDIO // OPENWAKEWORD + WEBRTC VAD")
        self.standby_listen_lbl.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; color: {COLOR_TEXT_SECONDARY}; letter-spacing: 1px;"
        )
        lay.addWidget(self.standby_listen_lbl)

        return card

    # ------------------------------------------------------------------ #
    # Mode & State Synchronization
    # ------------------------------------------------------------------ #
    def _sync_mood_from_hero(self, expr: str) -> None:
        self.compact_core.set_expression(expr)

    def _sync_mood_from_compact(self, expr: str) -> None:
        self.hero_core.set_expression(expr)

    def sync_mode(self, has_messages: bool, vision_active: bool) -> bool:
        """Switch between Hero Tactical Core (0) and Multimodal HUD (1)."""
        multimodal = bool(has_messages or vision_active)
        self.page_stack.setCurrentIndex(1 if multimodal else 0)
        self.right_stack.setCurrentIndex(1 if vision_active else 0)
        return multimodal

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
    ) -> None:
        """Push real hardware and microservice telemetry into Hero & Multimodal widgets."""
        # 1. Hardware gauges (Hero Right Rail + Standby + Vision VRAM bar)
        if hw.cuda_available and hw.vram_total_gb > 0:
            self.hw_tag_lbl.setText(f"{hw.gpu_name} · {hw.vram_total_gb:.0f}GB")
            self.vram_gauge.set_reading(f"{hw.vram_percent:.0f}%", hw.vram_percent / 100.0, COLOR_SECONDARY)
            temp_val = hw.gpu_temp_c if hw.gpu_temp_c is not None else 45
            self.temp_gauge.set_reading(
                f"{hw.gpu_temp_c}°C" if hw.gpu_temp_c is not None else "N/A",
                min(1.0, temp_val / 95.0) if hw.gpu_temp_c is not None else 0.3,
                COLOR_SECONDARY,
            )
            self.load_gauge.set_reading(f"{hw.gpu_load_percent:.0f}%", hw.gpu_load_percent / 100.0, COLOR_SECONDARY)
            self.standby_hw_lbl.setText(
                f"{hw.gpu_name} // VRAM {hw.vram_used_gb:.1f}/{hw.vram_total_gb:.1f} GB ({hw.vram_percent:.0f}%)"
            )
        else:
            self.hw_tag_lbl.setText("CPU MODE")
            self.vram_gauge.set_reading("CPU", 0.0, COLOR_TEXT_MUTED)
            self.temp_gauge.set_reading("N/A", 0.0, COLOR_TEXT_MUTED)
            self.load_gauge.set_reading(f"{hw.ram_percent:.0f}%", hw.ram_percent / 100.0, COLOR_PRIMARY)
            self.standby_hw_lbl.setText(f"RAM // {hw.ram_used_gb:.1f}/{hw.ram_total_gb:.1f} GB")

        # 2. Memory & Context (Hero Left Rail)
        mem_stats = brain_diag.get("memory_stats", {}) or {}
        epi_cnt = int(mem_stats.get("episodic_memory_count", 0) or 0)
        win_turns = int(mem_stats.get("conversation_window_size", 0) or 0)
        max_turns = max(1, int(config.get("brain", "max_conversation_turns", 10) or 10))
        ctx_ratio = min(1.0, win_turns / max(1.0, float(max_turns * 2)))
        self.mem_vectors_lbl.setText(f"{epi_cnt} items")
        self.mem_ctx_pct_lbl.setText(f"{int(round(ctx_ratio * 100))}%")
        self.mem_ctx_meter.set_value(ctx_ratio, COLOR_PRIMARY)

        # Active recognized face or local profile user
        faces = vision_broadcast.get("recognized_faces") or []
        active_identity = str(faces[0]) if faces else ""
        if not active_identity:
            try:
                from brain.persona import _load_json, _PROFILE_PATH

                prof = _load_json(_PROFILE_PATH, {})
                active_identity = str(prof.get("user_name") or "Local User")
            except Exception:
                active_identity = "Local User"
        self.mem_identity_lbl.setText(active_identity)
        self.chat_view.set_active_user_label(active_identity if faces else "USER")

        offline = bool(brain_diag.get("offline_mode", config.get("brain", "offline_mode", False)))
        self.mem_seal_lbl.setText("SEALED" if offline else "LOCAL+WIKI")

        # 3. Active Subsystems (Hero Right Rail)
        b_avail = bool(brain_diag.get("ollama_available", False))
        b_model = str(brain_diag.get("model") or config.get("brain", "preferred_model", "qwen2.5:3b"))
        b_dot, b_lbl, b_spark = self._sub_rows["brain"]
        b_lbl.setText(b_model)
        b_col = COLOR_PRIMARY if b_avail else COLOR_SECONDARY
        b_dot.setStyleSheet(f"color: {b_col}; font-size: 8px;")
        b_spark.push_sample(0.85 if ai_busy else (0.45 if b_avail else 0.15), b_col)
        self.standby_brain_lbl.setText(
            f"BRAIN // {b_model.upper()} ({'CONNECTED' if b_avail else 'STANDBY'})"
        )

        l_state_u = (listen_state or "STANDBY").upper()
        l_dot, l_lbl, l_spark = self._sub_rows["listen"]
        l_active = l_state_u in ("WAKEWORD", "RECORDING", "PROCESSING", "FOLLOW_UP", "STT_LOADING")
        l_col = COLOR_PRIMARY if l_active else COLOR_TEXT_MUTED
        l_dot.setStyleSheet(f"color: {l_col}; font-size: 8px;")
        stt_model = str(listen_diag.get("stt_model") or config.get("audio", "stt_profile", "auto"))
        stt_dev = str(listen_diag.get("stt_device") or "auto").upper()
        stt_langs = str(
            listen_diag.get("stt_languages")
            or ",".join(config.get("audio", "stt_languages", ["en", "te"]) or ["en", "te"])
        ).upper()
        l_lbl.setText(f"{stt_model} ({stt_dev}) [{stt_langs}]")
        noise_rms = float(listen_diag.get("ambient_noise_floor_rms") or 40.0)
        l_spark.push_sample(min(1.0, max(0.15, noise_rms / 450.0)), l_col)
        self.standby_listen_lbl.setText(
            f"AUDIO // {l_state_u} · {stt_model.upper()} ({stt_dev}) [{stt_langs}] · NOISE {noise_rms:.0f} RMS"
        )

        s_muted = bool(speak_diag.get("is_muted", False))
        s_loaded = bool(speak_diag.get("loaded", False))
        s_dot, _, s_spark = self._sub_rows["speak"]
        s_col = COLOR_TEXT_MUTED if s_muted else (COLOR_SUCCESS if s_loaded else COLOR_PRIMARY)
        s_dot.setStyleSheet(f"color: {s_col}; font-size: 8px;")
        s_lat = float(speak_diag.get("last_latency_ms") or 110.0)
        s_spark.push_sample(0.2 if s_muted else min(1.0, max(0.25, s_lat / 400.0)), s_col)

        v_status = str(vision_diag.get("status", "stopped")).upper()
        v_model = str(vision_diag.get("yolo_model") or config.get("vision", "yolo_model", "yoloe-26m-seg.pt"))
        v_short = v_model.replace(".pt", "").upper()
        v_dot, v_lbl, v_spark = self._sub_rows["vision"]
        v_lbl.setText(f"{v_short} + ArcFace")
        v_online = v_status == "ONLINE"
        v_col = COLOR_PRIMARY if v_online else COLOR_SECONDARY
        v_dot.setStyleSheet(f"color: {v_col}; font-size: 8px;")
        v_inf = float(vision_diag.get("inference_ms") or 0.0)
        v_spark.push_sample(min(1.0, max(0.22, v_inf / 60.0)) if v_online else 0.18, v_col)

        active_cnt = int(b_avail) + int(l_active) + int(not s_muted) + int(v_online)
        self.sub_count_lbl.setText(f"{active_cnt} / 4")

        # 4. Vision panel live telemetry
        self.vision_panel.update_live_telemetry(
            vision_diag,
            vision_broadcast,
            hw.gpu_name,
            hw.vram_used_gb,
            hw.vram_total_gb,
            hw.vram_percent,
        )
