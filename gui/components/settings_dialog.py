import os
import glob
import json
from PyQt6.QtWidgets import (
    QDialog, QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
    QPushButton, QTabWidget, QComboBox, QSlider, QSpinBox, 
    QCheckBox, QFileDialog, QFrame, QMessageBox, QLineEdit
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QCursor
from config_manager import config, DEFAULT_CONFIG

class SettingsDialog(QDialog):
    settings_applied = pyqtSignal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Dhatri — Preferences & Hardware Settings")
        self.resize(620, 660)
        self.setMinimumSize(560, 600)
        
        self.setStyleSheet("""
            QDialog {
                background-color: #07090d;
                border: 1px solid rgba(56, 189, 248, 0.25);
                border-radius: 2px;
            }
            QLabel {
                color: #f0f6fc;
                font-family: 'Inter', 'Segoe UI', sans-serif;
                font-size: 13px;
            }
            QTabWidget::pane {
                border: 1px solid rgba(255, 255, 255, 0.08);
                background-color: #0e121a;
                border-radius: 2px;
                padding: 12px;
            }
            QTabBar::tab {
                background: rgba(14, 18, 26, 0.7);
                color: #8896ab;
                padding: 8px 14px;
                border-top-left-radius: 2px;
                border-top-right-radius: 2px;
                margin-right: 4px;
                font-family: 'JetBrains Mono', 'Consolas', monospace;
                font-weight: 600;
                font-size: 11px;
                letter-spacing: 0.8px;
            }
            QTabBar::tab:selected {
                background: #0e121a;
                color: #38bdf8;
                border: 1px solid rgba(56, 189, 248, 0.45);
                border-bottom: 2px solid #38bdf8;
            }
            QComboBox, QSpinBox {
                background-color: #07090d;
                color: #f0f6fc;
                border: 1px solid rgba(255, 255, 255, 0.14);
                border-radius: 2px;
                padding: 6px 10px;
                font-size: 12px;
            }
            QComboBox QAbstractItemView {
                background-color: #0e121a;
                color: #f0f6fc;
                selection-background-color: rgba(56, 189, 248, 0.25);
                border: 1px solid rgba(56, 189, 248, 0.35);
            }
            QLineEdit {
                background-color: #07090d;
                color: #f0f6fc;
                border: 1px solid rgba(255, 255, 255, 0.14);
                border-radius: 2px;
                padding: 6px 10px;
                font-size: 12px;
            }
            QLineEdit:disabled {
                color: #8896ab;
                background-color: #0a0d14;
            }
            QSlider::groove:horizontal {
                height: 5px;
                background: #131924;
                border-radius: 2px;
            }
            QSlider::sub-page:horizontal {
                background: #38bdf8;
                border-radius: 2px;
            }
            QSlider::handle:horizontal {
                background: #f0f6fc;
                border: 1px solid #38bdf8;
                width: 14px;
                margin-top: -5px;
                margin-bottom: -5px;
                border-radius: 2px;
            }
            QCheckBox {
                color: #f0f6fc;
                font-size: 13px;
                spacing: 8px;
            }
            QCheckBox::indicator {
                width: 16px;
                height: 16px;
                border-radius: 2px;
                border: 1px solid rgba(255, 255, 255, 0.2);
                background-color: #07090d;
            }
            QCheckBox::indicator:checked {
                background-color: #38bdf8;
                border-color: #7dd3fc;
            }
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(14)

        # Header Title
        title_box = QHBoxLayout()
        title_lbl = QLabel("DHATRI // SYSTEM CONFIGURATION")
        title_lbl.setStyleSheet(
            "font-family: 'Space Grotesk', 'Bahnschrift', 'Segoe UI', sans-serif; "
            "font-size: 15px; font-weight: 700; letter-spacing: 2px; color: #38bdf8;"
        )
        title_box.addWidget(title_lbl)
        title_box.addStretch(1)
        layout.addLayout(title_box)

        # Tabs
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, stretch=1)

        # 1. Audio Tab
        self.audio_tab = self._create_audio_tab()
        self.tabs.addTab(self.audio_tab, "AUDIO")

        # 2. Voice Tab
        self.voice_tab = self._create_voice_tab()
        self.tabs.addTab(self.voice_tab, "VOICE")

        # 3. Vision Tab
        self.vision_tab = self._create_vision_tab()
        self.tabs.addTab(self.vision_tab, "VISION")

        # 4. Brain Tab
        self.brain_tab = self._create_brain_tab()
        self.tabs.addTab(self.brain_tab, "BRAIN")

        # 5. General Tab
        self.general_tab = self._create_general_tab()
        self.tabs.addTab(self.general_tab, "GENERAL")

        # Bottom Buttons
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(10)

        reset_btn = QPushButton("RESET DEFAULTS")
        reset_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        reset_btn.setStyleSheet("""
            QPushButton {
                background: rgba(255, 255, 255, 0.04);
                color: #94a3b8;
                border: 1px solid rgba(255, 255, 255, 0.1);
                border-radius: 2px;
                padding: 7px 14px;
                font-family: 'JetBrains Mono', 'Consolas', monospace;
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton:hover {
                color: #f87171;
                border-color: #f87171;
            }
        """)
        reset_btn.clicked.connect(self._reset_defaults)
        btn_layout.addWidget(reset_btn)

        btn_layout.addStretch(1)

        cancel_btn = QPushButton("CANCEL")
        cancel_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        cancel_btn.setStyleSheet("""
            QPushButton {
                background: rgba(255, 255, 255, 0.04);
                color: #94a3b8;
                border: 1px solid rgba(255, 255, 255, 0.1);
                border-radius: 2px;
                padding: 7px 16px;
                font-family: 'JetBrains Mono', 'Consolas', monospace;
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton:hover {
                color: #f0f6fc;
                border-color: rgba(56, 189, 248, 0.45);
            }
        """)
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(cancel_btn)

        save_btn = QPushButton("SAVE & APPLY")
        save_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        save_btn.setStyleSheet("""
            QPushButton {
                background: #38bdf8;
                color: #07090d;
                font-family: 'JetBrains Mono', 'Consolas', monospace;
                font-size: 11px;
                font-weight: 700;
                letter-spacing: 1px;
                border-radius: 2px;
                padding: 7px 20px;
                border: none;
            }
            QPushButton:hover {
                background: #7dd3fc;
            }
        """)
        save_btn.clicked.connect(self._save_and_apply)
        btn_layout.addWidget(save_btn)

        layout.addLayout(btn_layout)

    def _create_audio_tab(self) -> QWidget:
        tab = QWidget()
        vbox = QVBoxLayout(tab)
        vbox.setSpacing(14)

        # Input Device (Microphone)
        vbox.addWidget(QLabel("<b>Microphone Input Device:</b>"))
        self.input_combo = QComboBox()
        self.input_combo.addItem("Auto (Recommended Physical Mic)", None)

        try:
            from listen_microservice.stream_manager import is_virtual_device
        except Exception:
            def is_virtual_device(name: str) -> bool:
                return any(k in (name or "").lower() for k in ("wo mic", "cable", "virtual", "mapper"))

        saved_name = config.get("audio", "input_device_name")
        saved_host = config.get("audio", "input_device_host_api")
        saved_input = config.get("audio", "input_device_index")
        matched_combo_idx = -1

        try:
            import sounddevice as sd
            devices = sd.query_devices()
            seen = set()
            for i, d in enumerate(devices):
                if d["max_input_channels"] > 0:
                    raw_name = str(d["name"])
                    host_api = int(d["hostapi"])
                    key = f"{raw_name} ({host_api})"
                    if key in seen:
                        continue
                    seen.add(key)
                    is_virt = is_virtual_device(raw_name)
                    label = f"{raw_name} (API {host_api}){' [Virtual]' if is_virt else ''}"
                    payload = {
                        "index": i,
                        "name": raw_name,
                        "hostapi": host_api,
                        "is_virtual": is_virt,
                    }
                    self.input_combo.addItem(label, payload)
                    combo_pos = self.input_combo.count() - 1
                    if saved_name and raw_name.lower().startswith(saved_name.lower()):
                        if saved_host is None or host_api == int(saved_host):
                            matched_combo_idx = combo_pos
                    elif matched_combo_idx < 0 and saved_input is not None and i == int(saved_input) and not is_virt:
                        matched_combo_idx = combo_pos
        except Exception as e:
            print(f"[Settings] Error querying input devices: {e}")

        if matched_combo_idx >= 0:
            self.input_combo.setCurrentIndex(matched_combo_idx)

        vbox.addWidget(self.input_combo)

        # Wake Word Model
        vbox.addWidget(QLabel("<b>Wake Word Model:</b>"))
        self.ww_model_combo = QComboBox()
        model_options = [
            ("Custom 'Dhatri' (dhatri.onnx)", "dhatri.onnx"),
            ("Built-in 'Hey Jarvis' (High Accuracy)", "hey_jarvis"),
            ("Built-in 'Alexa'", "alexa"),
            ("Built-in 'Hey Mycroft'", "hey_mycroft"),
        ]
        for label, val in model_options:
            self.ww_model_combo.addItem(label, val)
        saved_model = config.get("audio", "wake_word_model", "dhatri.onnx")
        m_idx = self.ww_model_combo.findData(saved_model)
        if m_idx >= 0:
            self.ww_model_combo.setCurrentIndex(m_idx)
        vbox.addWidget(self.ww_model_combo)

        # Output Device (Speakers)
        vbox.addWidget(QLabel("<b>Speaker Output Device:</b>"))
        self.output_combo = QComboBox()
        self.output_combo.addItem("System Default", None)
        saved_out_name = config.get("audio", "output_device_name")
        saved_out_host = config.get("audio", "output_device_host_api")
        saved_output = config.get("audio", "output_device_index")
        matched_out_idx = -1
        try:
            import sounddevice as sd
            devices = sd.query_devices()
            seen = set()
            for i, d in enumerate(devices):
                if d['max_output_channels'] > 0:
                    raw_name = str(d['name'])
                    host_api = int(d['hostapi'])
                    key = f"{raw_name} ({host_api})"
                    if key not in seen:
                        seen.add(key)
                        payload = {"index": i, "name": raw_name, "hostapi": host_api}
                        self.output_combo.addItem(f"{raw_name} (API {host_api})", payload)
                        pos = self.output_combo.count() - 1
                        if saved_out_name and raw_name.lower().startswith(saved_out_name.lower()):
                            if saved_out_host is None or host_api == int(saved_out_host):
                                matched_out_idx = pos
                        elif matched_out_idx < 0 and saved_output is not None and i == int(saved_output):
                            matched_out_idx = pos
        except Exception as e:
            print(f"[Settings] Error querying output devices: {e}")

        if matched_out_idx >= 0:
            self.output_combo.setCurrentIndex(matched_out_idx)

        vbox.addWidget(self.output_combo)

        # Wake Word Sensitivity
        ww_val = config.get("audio", "wake_word_threshold", 0.3)
        self.ww_lbl = QLabel(f"<b>Wake Word Sensitivity Threshold:</b> {ww_val:.2f} (Lower = More Sensitive)")
        vbox.addWidget(self.ww_lbl)

        self.ww_slider = QSlider(Qt.Orientation.Horizontal)
        self.ww_slider.setRange(10, 80)
        self.ww_slider.setValue(int(ww_val * 100))
        self.ww_slider.valueChanged.connect(
            lambda v: self.ww_lbl.setText(f"<b>Wake Word Sensitivity Threshold:</b> {v/100.0:.2f} (Lower = More Sensitive)")
        )
        vbox.addWidget(self.ww_slider)

        # Silence Duration Threshold
        silence_val = config.get("audio", "silence_threshold", 1.2)
        self.silence_lbl = QLabel(f"<b>Silence Stop Threshold:</b> {silence_val:.1f}s")
        vbox.addWidget(self.silence_lbl)

        self.silence_slider = QSlider(Qt.Orientation.Horizontal)
        self.silence_slider.setRange(8, 30)  # 0.8s to 3.0s
        self.silence_slider.setValue(int(silence_val * 10))
        self.silence_slider.valueChanged.connect(
            lambda v: self.silence_lbl.setText(f"<b>Silence Stop Threshold:</b> {v/10.0:.1f}s")
        )
        vbox.addWidget(self.silence_slider)

        self.barge_in_check = QCheckBox(
            "Allow Wake-Word Barge-In while Dhatri speaks (best with headphones)"
        )
        self.barge_in_check.setChecked(config.get("audio", "barge_in_enabled", False))
        vbox.addWidget(self.barge_in_check)

        # Multilingual STT Profile & Language Pair Row
        stt_row = QHBoxLayout()
        stt_row.setSpacing(10)

        models_dir = os.path.abspath(
            os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                "listen_microservice",
                "models",
            )
        )
        try:
            from listen_microservice.transcriber import is_whisper_model_cached

            def _cache_tag(model_name: str) -> str:
                return " [Cached]" if is_whisper_model_cached(model_name, models_dir) else " [Download Needed]"
        except Exception:
            def _cache_tag(_model_name: str) -> str:
                return ""

        stt_prof_col = QVBoxLayout()
        stt_prof_col.addWidget(QLabel("<b>Speech Recognition Engine:</b>"))
        self.stt_profile_combo = QComboBox()
        for label, val in [
            ("Auto (VRAM-Safe GPU)", "auto"),
            (f"Max Telugu & Slang (turbo GPU){_cache_tag('large-v3-turbo')}", "turbo_gpu"),
            (f"Balanced Multilingual (small GPU){_cache_tag('small')}", "balanced_gpu"),
            (f"Fast English Only (base.en CPU){_cache_tag('base.en')}", "cpu_fast"),
        ]:
            self.stt_profile_combo.addItem(label, val)
        saved_stt_prof = str(config.get("audio", "stt_profile", "auto") or "auto")
        sp_idx = self.stt_profile_combo.findData(saved_stt_prof)
        if sp_idx >= 0:
            self.stt_profile_combo.setCurrentIndex(sp_idx)
        stt_prof_col.addWidget(self.stt_profile_combo)
        stt_row.addLayout(stt_prof_col, stretch=1)

        stt_lang_col = QVBoxLayout()
        stt_lang_col.addWidget(QLabel("<b>Recognized Languages:</b>"))
        self.stt_lang_combo = QComboBox()
        for label, val in [
            ("English + Telugu (Recommended)", ("en", "te")),
            ("English + Telugu + Hindi", ("en", "te", "hi")),
            ("English + Hindi", ("en", "hi")),
            ("English Only", ("en",)),
        ]:
            self.stt_lang_combo.addItem(label, list(val))
        raw_langs = config.get("audio", "stt_languages", ["en", "te"]) or ["en", "te"]
        norm_langs = [str(c).strip().lower() for c in raw_langs if str(c).strip()]
        if "hi" in norm_langs and "te" in norm_langs:
            target_langs = ["en", "te", "hi"]
        elif "hi" in norm_langs and "te" not in norm_langs:
            target_langs = ["en", "hi"]
        elif "te" in norm_langs:
            target_langs = ["en", "te"]
        elif norm_langs == ["en"]:
            target_langs = ["en"]
        else:
            target_langs = ["en", "te"]
        sl_idx = self.stt_lang_combo.findData(target_langs)
        if sl_idx >= 0:
            self.stt_lang_combo.setCurrentIndex(sl_idx)
        stt_lang_col.addWidget(self.stt_lang_combo)
        stt_row.addLayout(stt_lang_col, stretch=1)
        vbox.addLayout(stt_row)

        # Wake-Word Silero VAD Gate & Follow-Up Window Row
        vad_fu_row = QHBoxLayout()
        vad_fu_row.setSpacing(12)

        ww_vad_col = QVBoxLayout()
        ww_vad_val = float(config.get("audio", "wake_word_vad_threshold", 0.25))
        self.ww_vad_lbl = QLabel(
            f"<b>Wake Silero VAD Gate:</b> {ww_vad_val:.2f} (0=Off)"
        )
        ww_vad_col.addWidget(self.ww_vad_lbl)
        self.ww_vad_slider = QSlider(Qt.Orientation.Horizontal)
        self.ww_vad_slider.setRange(0, 60)
        self.ww_vad_slider.setValue(int(round(ww_vad_val * 100)))
        self.ww_vad_slider.valueChanged.connect(
            lambda v: self.ww_vad_lbl.setText(
                f"<b>Wake Silero VAD Gate:</b> {v/100.0:.2f} (0=Off)"
            )
        )
        ww_vad_col.addWidget(self.ww_vad_slider)
        vad_fu_row.addLayout(ww_vad_col, stretch=1)

        fu_col = QVBoxLayout()
        fu_val = float(config.get("audio", "follow_up_window_sec", 4.5))
        self.follow_up_lbl = QLabel(
            f"<b>Follow-Up Listen Window:</b> {fu_val:.1f}s (0=Off)"
        )
        fu_col.addWidget(self.follow_up_lbl)
        self.follow_up_slider = QSlider(Qt.Orientation.Horizontal)
        self.follow_up_slider.setRange(0, 80)  # 0.0s to 8.0s
        self.follow_up_slider.setValue(int(round(fu_val * 10)))
        self.follow_up_slider.valueChanged.connect(
            lambda v: self.follow_up_lbl.setText(
                f"<b>Follow-Up Listen Window:</b> {v/10.0:.1f}s (0=Off)"
            )
        )
        fu_col.addWidget(self.follow_up_slider)
        vad_fu_row.addLayout(fu_col, stretch=1)
        vbox.addLayout(vad_fu_row)

        self.stt_slang_check = QCheckBox(
            "Boost Gen-Z / Internet Slang & Tenglish Vocabulary (Hotwords + Prompt)"
        )
        self.stt_slang_check.setChecked(
            bool(config.get("audio", "stt_slang_hotwords_enabled", True))
        )
        vbox.addWidget(self.stt_slang_check)

        self.stt_hotwords_edit = QLineEdit()
        self.stt_hotwords_edit.setPlaceholderText(
            "Optional extra slang/names (comma-separated, e.g. Hardik, macha, cooked)"
        )
        saved_hotwords = config.get("audio", "stt_custom_hotwords", []) or []
        if isinstance(saved_hotwords, list) and saved_hotwords:
            self.stt_hotwords_edit.setText(", ".join(str(x) for x in saved_hotwords))
        vbox.addWidget(self.stt_hotwords_edit)

        vbox.addStretch(1)
        return tab

    def _create_voice_tab(self) -> QWidget:
        tab = QWidget()
        vbox = QVBoxLayout(tab)
        vbox.setSpacing(12)

        vbox.addWidget(QLabel("<b>Reference Voice for Cloning:</b>"))
        voice_row = QHBoxLayout()
        self.voice_combo = QComboBox()

        speak_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "speak_microservice"
        )
        wav_files = glob.glob(os.path.join(speak_dir, "*.wav"))
        for wav in wav_files:
            fname = os.path.basename(wav)
            self.voice_combo.addItem(fname, os.path.abspath(wav))

        saved_voice = str(config.get("voice", "default_voice", "default_voice.wav") or "default_voice.wav")
        resolved_saved = saved_voice if os.path.isabs(saved_voice) else os.path.abspath(os.path.join(speak_dir, saved_voice))
        idx = self.voice_combo.findData(resolved_saved)
        if idx < 0:
            idx = self.voice_combo.findText(os.path.basename(saved_voice))
        if idx >= 0:
            self.voice_combo.setCurrentIndex(idx)
        elif os.path.exists(resolved_saved):
            self.voice_combo.addItem(f"Custom: {os.path.basename(resolved_saved)}", resolved_saved)
            self.voice_combo.setCurrentIndex(self.voice_combo.count() - 1)

        voice_row.addWidget(self.voice_combo, stretch=1)

        browse_btn = QPushButton("📁 Browse...")
        browse_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        browse_btn.setStyleSheet(
            "padding: 6px 12px; background: #1a2236; color: #38bdf8; "
            "border: 1px solid rgba(56, 189, 248, 0.3); border-radius: 6px;"
        )
        browse_btn.clicked.connect(self._browse_voice_file)
        voice_row.addWidget(browse_btn)
        vbox.addLayout(voice_row)

        # Base Speaker Accent + Clone Mode Row
        voice_opts_row = QHBoxLayout()
        voice_opts_row.setSpacing(10)

        spkr_col = QVBoxLayout()
        spkr_col.addWidget(QLabel("<b>Base Speaker Accent:</b>"))
        self.base_speaker_combo = QComboBox()
        for label, val in [
            ("American English (EN-US)", "EN-US"),
            ("Neutral English (EN-Default)", "EN-Default"),
            ("Indian English (EN_INDIA)", "EN_INDIA"),
            ("British English (EN-BR)", "EN-BR"),
            ("Australian English (EN-AU)", "EN-AU"),
        ]:
            self.base_speaker_combo.addItem(label, val)
        b_idx = self.base_speaker_combo.findData(config.get("voice", "base_speaker", "EN-US"))
        if b_idx >= 0:
            self.base_speaker_combo.setCurrentIndex(b_idx)
        spkr_col.addWidget(self.base_speaker_combo)
        voice_opts_row.addLayout(spkr_col, stretch=1)

        clone_col = QVBoxLayout()
        clone_col.addWidget(QLabel("<b>Voice Cloning Mode:</b>"))
        self.clone_mode_combo = QComboBox()
        for label, val in [
            ("Auto (44.1 kHz Direct unless custom voice)", "auto"),
            ("Always Clone (OpenVoice 22.05 kHz)", "always"),
            ("Off (Base Speaker Only — Fastest)", "off"),
        ]:
            self.clone_mode_combo.addItem(label, val)
        c_idx = self.clone_mode_combo.findData(config.get("voice", "clone_mode", "auto"))
        if c_idx >= 0:
            self.clone_mode_combo.setCurrentIndex(c_idx)
        clone_col.addWidget(self.clone_mode_combo)
        voice_opts_row.addLayout(clone_col, stretch=1)
        vbox.addLayout(voice_opts_row)

        # Voice Speech Speed
        speed_val = float(config.get("voice", "speed", 1.0))
        self.speed_lbl = QLabel(f"<b>Speech Speed:</b> {speed_val:.1f}x")
        vbox.addWidget(self.speed_lbl)

        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(8, 14)  # 0.8x to 1.4x
        self.speed_slider.setValue(int(round(speed_val * 10)))
        self.speed_slider.valueChanged.connect(
            lambda v: self.speed_lbl.setText(f"<b>Speech Speed:</b> {v/10.0:.1f}x")
        )
        vbox.addWidget(self.speed_slider)

        # Naturalness / Expressiveness (sdp_ratio)
        sdp_val = float(config.get("voice", "sdp_ratio", 0.45))
        self.expr_lbl = QLabel(f"<b>Natural Cadence / Expressiveness:</b> {sdp_val:.2f} (Higher = More Natural Rhythm)")
        vbox.addWidget(self.expr_lbl)

        self.expr_slider = QSlider(Qt.Orientation.Horizontal)
        self.expr_slider.setRange(15, 70)
        self.expr_slider.setValue(int(round(sdp_val * 100)))
        self.expr_slider.valueChanged.connect(
            lambda v: self.expr_lbl.setText(
                f"<b>Natural Cadence / Expressiveness:</b> {v/100.0:.2f} (Higher = More Natural Rhythm)"
            )
        )
        vbox.addWidget(self.expr_slider)

        notice = QLabel(
            "💡 <i>Tip: 'Auto' skips redundant voice conversion when your reference matches the base voice, "
            "delivering crisp 44.1 kHz audio ~3x faster and saving ~260 MB VRAM.</i>"
        )
        notice.setWordWrap(True)
        notice.setStyleSheet("color: #64748b; font-size: 12px; margin-top: 8px;")
        vbox.addWidget(notice)

        vbox.addStretch(1)
        return tab

    def _browse_voice_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Reference Voice Audio", "", "Audio Files (*.wav *.mp3 *.ogg)"
        )
        if file_path:
            name = os.path.basename(file_path)
            idx = self.voice_combo.findData(file_path)
            if idx >= 0:
                self.voice_combo.setCurrentIndex(idx)
            else:
                self.voice_combo.addItem(f"Custom: {name}", file_path)
                self.voice_combo.setCurrentIndex(self.voice_combo.count() - 1)

    def _create_vision_tab(self) -> QWidget:
        tab = QWidget()
        vbox = QVBoxLayout(tab)
        vbox.setSpacing(14)

        # Camera Device Index
        vbox.addWidget(QLabel("<b>Camera Device Index:</b>"))
        cam_row = QHBoxLayout()
        self.cam_spin = QSpinBox()
        self.cam_spin.setRange(0, 8)
        self.cam_spin.setValue(config.get("vision", "camera_index", 0))
        self.cam_spin.setFixedWidth(80)
        cam_row.addWidget(self.cam_spin)
        cam_note = QLabel("<i>(0 is usually built-in laptop camera; 1+ is external USB or OBS)</i>")
        cam_note.setStyleSheet("color: #64748b; font-size: 11px;")
        cam_row.addWidget(cam_note)
        cam_row.addStretch(1)
        vbox.addLayout(cam_row)

        # Object Detection Model Tier
        vbox.addWidget(QLabel("<b>Object Detection Model (FP16 CUDA):</b>"))
        self.yolo_model_combo = QComboBox()
        yolo_options = [
            ("YOLOE-26m (Open-Vocab) — Desk & Everyday Objects (~252 MB VRAM)", "yoloe-26m-seg.pt"),
            ("YOLOE-26s (Open-Vocab Fast) — Low VRAM (~116 MB VRAM)", "yoloe-26s-seg.pt"),
            ("YOLO26m (Closed COCO-80) — Max COCO Precision (~160 MB VRAM)", "yolo26m.pt"),
            ("YOLO26s (Closed COCO-80) — Fast COCO (~95 MB VRAM)", "yolo26s.pt"),
        ]
        for label, val in yolo_options:
            self.yolo_model_combo.addItem(label, val)
        saved_yolo = config.get("vision", "yolo_model", "yoloe-26m-seg.pt")
        y_idx = self.yolo_model_combo.findData(saved_yolo)
        if y_idx >= 0:
            self.yolo_model_combo.setCurrentIndex(y_idx)
        self._last_model_is_yoloe = "yoloe" in str(
            self.yolo_model_combo.currentData() or saved_yolo
        ).lower()
        vbox.addWidget(self.yolo_model_combo)

        # Open-Vocabulary Target Classes (YOLOE-26 only)
        vbox.addWidget(QLabel("<b>Open-Vocab Target Classes (YOLOE-26):</b>"))
        vocab_row = QHBoxLayout()
        vocab_row.setSpacing(6)
        self.open_vocab_edit = QLineEdit()
        self.open_vocab_edit.setPlaceholderText(
            "Built-in preset (55 indoor/desk classes) — or comma-separated list"
        )
        saved_vocab = config.get("vision", "open_vocab_classes", [])
        if isinstance(saved_vocab, list) and saved_vocab:
            self.open_vocab_edit.setText(", ".join(str(x) for x in saved_vocab))
        elif isinstance(saved_vocab, str) and saved_vocab.strip():
            self.open_vocab_edit.setText(saved_vocab.strip())
        vocab_row.addWidget(self.open_vocab_edit, stretch=1)

        self.prefill_vocab_btn = QPushButton("Prefill Preset")
        self.prefill_vocab_btn.setToolTip("Populate built-in 55 indoor/desk classes for editing")
        self.prefill_vocab_btn.setStyleSheet(
            "background: #1e293b; color: #cbd5e1; border-radius: 6px; padding: 6px 10px; font-size: 11px;"
        )
        self.prefill_vocab_btn.clicked.connect(self._prefill_open_vocab_preset)
        vocab_row.addWidget(self.prefill_vocab_btn)

        self.clear_vocab_btn = QPushButton("Reset")
        self.clear_vocab_btn.setToolTip("Revert to built-in 55-class preset")
        self.clear_vocab_btn.setStyleSheet(
            "background: #1e293b; color: #cbd5e1; border-radius: 6px; padding: 6px 10px; font-size: 11px;"
        )
        self.clear_vocab_btn.clicked.connect(self.open_vocab_edit.clear)
        vocab_row.addWidget(self.clear_vocab_btn)
        vbox.addLayout(vocab_row)

        # Detection Resolution (imgsz)
        vbox.addWidget(QLabel("<b>Object Detection Resolution:</b>"))
        self.yolo_imgsz_combo = QComboBox()
        imgsz_options = [
            ("640px — Recommended for YOLOE Open-Vocab / Low VRAM", 640),
            ("800px — High Precision (~162–294 MB VRAM)", 800),
            ("960px — Max Small-Object Detail (Recommended for YOLO26 COCO)", 960),
        ]
        for label, val in imgsz_options:
            self.yolo_imgsz_combo.addItem(label, val)
        saved_imgsz = int(
            config.get("vision", "yolo_imgsz", 640 if self._last_model_is_yoloe else 960)
        )
        sz_idx = self.yolo_imgsz_combo.findData(saved_imgsz)
        if sz_idx >= 0:
            self.yolo_imgsz_combo.setCurrentIndex(sz_idx)
        vbox.addWidget(self.yolo_imgsz_combo)

        self.yolo_model_combo.currentIndexChanged.connect(self._on_yolo_model_changed)
        self._sync_open_vocab_controls(self._last_model_is_yoloe)

        # Frame Skip (Laptop Battery & Heat Saver)
        skip_val = config.get("vision", "inference_frame_skip", 4)
        self.skip_lbl = QLabel(f"<b>Inference Frame Skip:</b> Every {skip_val} frames")
        vbox.addWidget(self.skip_lbl)

        self.skip_slider = QSlider(Qt.Orientation.Horizontal)
        self.skip_slider.setRange(1, 16)
        self.skip_slider.setValue(skip_val)
        self.skip_slider.valueChanged.connect(
            lambda v: self.skip_lbl.setText(f"<b>Inference Frame Skip:</b> Every {v} frames")
        )
        vbox.addWidget(self.skip_slider)

        # Object Confidence Threshold
        conf_val = config.get("vision", "yolo_conf_threshold", 0.45)
        self.yolo_conf_lbl = QLabel(
            f"<b>Object Confidence Threshold:</b> {conf_val:.2f} (Higher = Fewer False Positives)"
        )
        vbox.addWidget(self.yolo_conf_lbl)

        self.yolo_conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.yolo_conf_slider.setRange(30, 75)
        self.yolo_conf_slider.setValue(int(round(conf_val * 100)))
        self.yolo_conf_slider.valueChanged.connect(
            lambda v: self.yolo_conf_lbl.setText(
                f"<b>Object Confidence Threshold:</b> {v/100.0:.2f} (Higher = Fewer False Positives)"
            )
        )
        vbox.addWidget(self.yolo_conf_slider)

        # Face Recognition Similarity Threshold (ArcFace Cosine Similarity)
        sim_val = config.get("vision", "face_similarity_threshold", 0.40)
        self.tol_lbl = QLabel(
            f"<b>Face Recognition Strictness (Min Similarity):</b> {sim_val:.2f} (Higher = Stricter)"
        )
        vbox.addWidget(self.tol_lbl)

        self.tol_slider = QSlider(Qt.Orientation.Horizontal)
        self.tol_slider.setRange(30, 55)
        self.tol_slider.setValue(int(round(sim_val * 100)))
        self.tol_slider.valueChanged.connect(
            lambda v: self.tol_lbl.setText(
                f"<b>Face Recognition Strictness (Min Similarity):</b> {v/100.0:.2f} (Higher = Stricter)"
            )
        )
        vbox.addWidget(self.tol_slider)

        # Face Enrollment Management
        face_mgr_row = QHBoxLayout()
        face_mgr_row.setSpacing(10)
        self.enroll_faces_btn = QPushButton("👤 Enroll / Manage Known Faces...")
        self.enroll_faces_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.enroll_faces_btn.setStyleSheet(
            "QPushButton { background: rgba(16, 185, 129, 0.15); color: #6ee7b7; "
            "border: 1px solid rgba(16, 185, 129, 0.35); border-radius: 6px; "
            "padding: 7px 14px; font-weight: 600; }"
            "QPushButton:hover { background: rgba(16, 185, 129, 0.28); color: #ffffff; }"
        )
        self.enroll_faces_btn.clicked.connect(self._open_face_enrollment)
        face_mgr_row.addWidget(self.enroll_faces_btn)

        self.enrolled_count_lbl = QLabel(self._format_known_faces_summary())
        self.enrolled_count_lbl.setStyleSheet("color: #94a3b8; font-size: 12px;")
        face_mgr_row.addWidget(self.enrolled_count_lbl)
        face_mgr_row.addStretch(1)
        vbox.addLayout(face_mgr_row)

        battery_tip = QLabel("💡 <b>Tip:</b> <b>YOLOE-26m</b> detects 55+ everyday objects (glasses, mugs, headphones, keys) with <b>0 MB CLIP VRAM</b> via CPU-cached text embeddings; face recognition runs on CPU.")
        battery_tip.setWordWrap(True)
        battery_tip.setStyleSheet("background: rgba(16, 185, 129, 0.1); border: 1px solid rgba(16, 185, 129, 0.25); border-radius: 6px; padding: 8px; color: #6ee7b7; font-size: 11px;")
        vbox.addWidget(battery_tip)

        vbox.addStretch(1)
        return tab

    def _create_brain_tab(self) -> QWidget:
        tab = QWidget()
        vbox = QVBoxLayout(tab)
        vbox.setSpacing(12)

        # Model Selection (auto + installed Ollama models)
        vbox.addWidget(QLabel("<b>Ollama LLM Model:</b>"))
        self.brain_model_combo = QComboBox()
        self.brain_model_combo.addItem(
            "Auto (Hardware-Adaptive — fits 4 GB VRAM)", "auto"
        )
        known_choices = ["qwen3.5:2b", "qwen3:1.7b", "qwen2.5:3b", "qwen3:4b", "qwen2.5:1.5b"]
        installed: list[str] = []
        try:
            parent = self.parent()
            if parent and getattr(parent, "brain_thread", None) and parent.brain_thread.engine:
                installed = parent.brain_thread.engine.ollama.list_models()
            else:
                from brain.ollama_client import OllamaClient

                url = str(config.get("brain", "ollama_url", "http://127.0.0.1:11434"))
                cli = OllamaClient(base_url=url)
                try:
                    installed = cli.list_models()
                finally:
                    cli.close()
            for m in installed:
                if m not in known_choices and "embed" not in m.lower():
                    known_choices.append(m)
        except Exception:
            installed = []

        for m in known_choices:
            tag = " [Installed]" if m in installed else ""
            self.brain_model_combo.addItem(f"{m}{tag}", m)

        saved_model = str(config.get("brain", "model", "auto") or "auto")
        m_idx = self.brain_model_combo.findData(saved_model)
        if m_idx < 0:
            self.brain_model_combo.addItem(saved_model, saved_model)
            m_idx = self.brain_model_combo.count() - 1
        self.brain_model_combo.setCurrentIndex(m_idx)
        vbox.addWidget(self.brain_model_combo)

        # Resource Profile & Thinking Mode Row
        row = QHBoxLayout()
        row.setSpacing(10)

        prof_col = QVBoxLayout()
        prof_col.addWidget(QLabel("<b>Resource Profile:</b>"))
        self.brain_profile_combo = QComboBox()
        for label, val in [
            ("Auto (Live VRAM Guard)", "auto"),
            ("Eco (1.5B–2B, Vision+TTS Safe)", "eco"),
            ("Balanced (2.5B–3B, 2K–3K Ctx)", "balanced"),
            ("Quality (4B, Full Reasoning)", "quality"),
            ("CPU Only (Half Threads)", "cpu"),
        ]:
            self.brain_profile_combo.addItem(label, val)
        p_idx = self.brain_profile_combo.findData(
            config.get("brain", "resource_profile", "auto")
        )
        if p_idx >= 0:
            self.brain_profile_combo.setCurrentIndex(p_idx)
        prof_col.addWidget(self.brain_profile_combo)
        row.addLayout(prof_col, stretch=1)

        think_col = QVBoxLayout()
        think_col.addWidget(QLabel("<b>Thinking Mode (Qwen 3):</b>"))
        self.brain_think_combo = QComboBox()
        for label, val in [
            ("Auto (Analytical Only)", "auto"),
            ("Off (Fastest Voice Reply)", "off"),
            ("On (Always Reason First)", "on"),
        ]:
            self.brain_think_combo.addItem(label, val)
        t_idx = self.brain_think_combo.findData(
            config.get("brain", "thinking_mode", "auto")
        )
        if t_idx >= 0:
            self.brain_think_combo.setCurrentIndex(t_idx)
        think_col.addWidget(self.brain_think_combo)
        row.addLayout(think_col, stretch=1)
        vbox.addLayout(row)

        # Context Window Cap
        vbox.addWidget(QLabel("<b>Max Context Window (Tokens):</b>"))
        self.brain_ctx_combo = QComboBox()
        for label, val in [
            ("1536 — Minimal VRAM", 1536),
            ("2048 — Recommended (4 GB RTX 3050)", 2048),
            ("3072 — Extended (Vision OFF)", 3072),
            ("4096 — Max (May Spill on 4 GB VRAM)", 4096),
        ]:
            self.brain_ctx_combo.addItem(label, val)
        c_idx = self.brain_ctx_combo.findData(int(config.get("brain", "num_ctx", 2048)))
        if c_idx >= 0:
            self.brain_ctx_combo.setCurrentIndex(c_idx)
        vbox.addWidget(self.brain_ctx_combo)

        # Toggles
        self.brain_memory_check = QCheckBox(
            "Enable 3-Tier Episodic Memory (ChromaDB + User Profile)"
        )
        self.brain_memory_check.setChecked(bool(config.get("brain", "memory_enabled", True)))
        vbox.addWidget(self.brain_memory_check)

        self.brain_offline_check = QCheckBox(
            "Strict Offline Mode (Disable external Wikipedia web lookups)"
        )
        self.brain_offline_check.setChecked(bool(config.get("brain", "offline_mode", False)))
        vbox.addWidget(self.brain_offline_check)

        self.brain_lazy_tts_check = QCheckBox(
            "Defer TTS GPU load when Voice is Muted (saves ~900 MB VRAM)"
        )
        self.brain_lazy_tts_check.setChecked(
            bool(config.get("brain", "lazy_load_tts_when_muted", True))
        )
        vbox.addWidget(self.brain_lazy_tts_check)

        self.brain_vlm_check = QCheckBox(
            "Enable Level-2 Snapshot VLM on deep visual queries (swaps VRAM via Moondream)"
        )
        self.brain_vlm_check.setChecked(bool(config.get("brain", "allow_vision_vlm", False)))
        vbox.addWidget(self.brain_vlm_check)

        # Memory & Learnings Reset Controls
        mem_row = QHBoxLayout()
        clear_mem_btn = QPushButton("🧹 Clear Episodic Memory")
        clear_mem_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        clear_mem_btn.setStyleSheet(
            "background: rgba(239, 68, 68, 0.14); color: #fca5a5; "
            "border: 1px solid rgba(239, 68, 68, 0.35); border-radius: 6px; padding: 6px 12px;"
        )
        clear_mem_btn.clicked.connect(self._clear_brain_episodic_memory)
        mem_row.addWidget(clear_mem_btn)

        clear_learn_btn = QPushButton("↺ Reset Learned Rules")
        clear_learn_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        clear_learn_btn.setStyleSheet(
            "background: rgba(255, 255, 255, 0.05); color: #cbd5e1; "
            "border: 1px solid rgba(255, 255, 255, 0.15); border-radius: 6px; padding: 6px 12px;"
        )
        clear_learn_btn.clicked.connect(self._clear_brain_learnings)
        mem_row.addWidget(clear_learn_btn)
        mem_row.addStretch(1)
        vbox.addLayout(mem_row)

        vbox.addStretch(1)
        return tab

    def _clear_brain_episodic_memory(self):
        reply = QMessageBox.question(
            self,
            "Clear Episodic Memory",
            "Delete all long-term ChromaDB conversation memories?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        try:
            parent = self.parent()
            if parent and getattr(parent, "brain_thread", None) and parent.brain_thread.engine:
                cnt = parent.brain_thread.engine.memory.clear_episodic_memory()
            else:
                from brain.memory import MemoryManager

                cnt = MemoryManager().clear_episodic_memory()
            QMessageBox.information(self, "Memory Cleared", f"Removed {cnt} episodic memories.")
        except Exception as exc:
            QMessageBox.warning(self, "Error", f"Could not clear memory: {exc}")

    def _clear_brain_learnings(self):
        reply = QMessageBox.question(
            self,
            "Reset Learned Rules",
            "Clear all recorded behavioral rules from learnings.json?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        try:
            from brain.persona import clear_learnings

            cnt = clear_learnings()
            QMessageBox.information(self, "Rules Reset", f"Cleared {cnt} behavioral rules.")
        except Exception as exc:
            QMessageBox.warning(self, "Error", f"Could not reset rules: {exc}")

    def _create_general_tab(self) -> QWidget:
        tab = QWidget()
        vbox = QVBoxLayout(tab)
        vbox.setSpacing(16)

        self.auto_send_check = QCheckBox("Hands-Free Auto-Send: Automatically submit speech commands")
        self.auto_send_check.setChecked(config.get("general", "auto_send", True))
        vbox.addWidget(self.auto_send_check)

        self.tray_check = QCheckBox("System Tray: Minimize to Windows system tray instead of closing")
        self.tray_check.setChecked(config.get("general", "minimize_to_tray", False))
        vbox.addWidget(self.tray_check)

        shortcut_card = QFrame()
        shortcut_card.setStyleSheet("background: rgba(255, 255, 255, 0.03); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 8px; padding: 12px;")
        sc_layout = QVBoxLayout(shortcut_card)
        sc_layout.addWidget(QLabel("<b>Keyboard Shortcuts Reference:</b>"))
        
        shortcuts = [
            ("Ctrl + Space", "Toggle microphone wake word listening"),
            ("Ctrl + Shift + Space", "Push-to-Talk (skip wake word, listen now)"),
            ("Ctrl + Shift + V", "Toggle live camera Vision HUD"),
            ("Ctrl + M", "Toggle voice output mute"),
            ("Escape", "Instantly interrupt / stop voice speech"),
            ("Ctrl + L", "Clear chat history"),
            ("Ctrl + ,", "Open Settings dialog"),
            ("F1 / Ctrl + I", "Open Hardware Diagnostics")
        ]
        for key, desc in shortcuts:
            lbl = QLabel(f"<code>{key}</code> — <span style='color: #94a3b8;'>{desc}</span>")
            lbl.setStyleSheet("font-size: 12px;")
            sc_layout.addWidget(lbl)
        
        vbox.addWidget(shortcut_card)
        vbox.addStretch(1)
        return tab

    def _sync_open_vocab_controls(self, is_yoloe: bool):
        self.open_vocab_edit.setEnabled(is_yoloe)
        self.prefill_vocab_btn.setEnabled(is_yoloe)
        self.clear_vocab_btn.setEnabled(is_yoloe)

    def _on_yolo_model_changed(self):
        model_val = str(self.yolo_model_combo.currentData() or "")
        is_yoloe = "yoloe" in model_val.lower()
        self._sync_open_vocab_controls(is_yoloe)
        if is_yoloe != getattr(self, "_last_model_is_yoloe", True):
            target_sz = 640 if is_yoloe else 960
            idx = self.yolo_imgsz_combo.findData(target_sz)
            if idx >= 0:
                self.yolo_imgsz_combo.setCurrentIndex(idx)
            self._last_model_is_yoloe = is_yoloe

    def _prefill_open_vocab_preset(self):
        from vision_microservice.object_engine import DEFAULT_OPEN_VOCAB_CLASSES

        self.open_vocab_edit.setText(", ".join(DEFAULT_OPEN_VOCAB_CLASSES))

    @staticmethod
    def _format_known_faces_summary() -> str:
        root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "vision_microservice", "known_faces")
        )
        if not os.path.isdir(root):
            return "0 people enrolled"
        valid_exts = (".png", ".jpg", ".jpeg", ".webp")
        count = 0
        for entry in os.listdir(root):
            path = os.path.join(root, entry)
            if os.path.isdir(path) and any(f.lower().endswith(valid_exts) for f in os.listdir(path)):
                count += 1
            elif entry.lower().endswith(valid_exts):
                count += 1
        return f"{count} {'person' if count == 1 else 'people'} enrolled"

    def _open_face_enrollment(self):
        from gui.components.face_enrollment_dialog import FaceEnrollmentDialog

        dlg = FaceEnrollmentDialog(self)
        dlg.faces_updated.connect(
            lambda people, templates: self.enrolled_count_lbl.setText(
                f"{people} {'person' if people == 1 else 'people'} ({templates} templates)"
            )
        )
        dlg.exec()

    def _reset_defaults(self):
        reply = QMessageBox.question(
            self, "Reset Settings", "Reset all settings to default values?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if reply == QMessageBox.StandardButton.Yes:
            config.config = json.loads(json.dumps(DEFAULT_CONFIG))
            config.save()
            self.settings_applied.emit(config.config)
            self.accept()

    def _save_and_apply(self):
        # Audio
        in_data = self.input_combo.currentData()
        if isinstance(in_data, dict):
            in_dev = in_data.get("index")
            in_name = in_data.get("name")
            in_host = in_data.get("hostapi")
            if in_data.get("is_virtual"):
                QMessageBox.warning(
                    self,
                    "Virtual Microphone Selected",
                    f"'{in_name}' is a virtual/loopback device. Unless you route your "
                    "mic through it, Dhatri will auto-fallback to your hardware microphone.",
                )
        else:
            in_dev = None
            in_name = None
            in_host = None

        out_data = self.output_combo.currentData()
        if isinstance(out_data, dict):
            out_dev = out_data.get("index")
            out_name = out_data.get("name")
            out_host = out_data.get("hostapi")
        else:
            out_dev = out_data
            out_name = None
            out_host = None
        ww_thresh = self.ww_slider.value() / 100.0
        ww_vad_thresh = self.ww_vad_slider.value() / 100.0
        follow_up_sec = self.follow_up_slider.value() / 10.0
        silence_thresh = self.silence_slider.value() / 10.0
        ww_model = self.ww_model_combo.currentData() or "dhatri.onnx"
        barge_in = self.barge_in_check.isChecked()
        stt_profile = self.stt_profile_combo.currentData() or "auto"
        stt_languages = list(self.stt_lang_combo.currentData() or ["en", "te"])
        stt_slang_enabled = self.stt_slang_check.isChecked()
        raw_hw = self.stt_hotwords_edit.text().strip()
        stt_custom_hotwords = [
            tok.strip() for tok in raw_hw.split(",") if tok.strip()
        ] if raw_hw else []

        config.update_section("audio", {
            "input_device_index": in_dev,
            "input_device_name": in_name,
            "input_device_host_api": in_host,
            "output_device_index": out_dev,
            "output_device_name": out_name,
            "output_device_host_api": out_host,
            "wake_word_threshold": ww_thresh,
            "wake_word_vad_threshold": ww_vad_thresh,
            "silence_threshold": silence_thresh,
            "wake_word_model": ww_model,
            "barge_in_enabled": barge_in,
            "follow_up_window_sec": follow_up_sec,
            "stt_profile": stt_profile,
            "stt_languages": stt_languages,
            "stt_slang_hotwords_enabled": stt_slang_enabled,
            "stt_custom_hotwords": stt_custom_hotwords,
        })

        # Voice
        voice_data = self.voice_combo.currentData() or self.voice_combo.currentText()
        speed = self.speed_slider.value() / 10.0
        base_speaker = self.base_speaker_combo.currentData() or "EN-US"
        clone_mode = self.clone_mode_combo.currentData() or "auto"
        sdp_ratio = self.expr_slider.value() / 100.0

        config.update_section("voice", {
            "default_voice": voice_data,
            "base_speaker": base_speaker,
            "clone_mode": clone_mode,
            "speed": speed,
            "sdp_ratio": sdp_ratio,
        })

        # Vision
        cam_idx = self.cam_spin.value()
        yolo_model = self.yolo_model_combo.currentData() or "yoloe-26m-seg.pt"
        yolo_imgsz = int(
            self.yolo_imgsz_combo.currentData()
            or (640 if "yoloe" in str(yolo_model).lower() else 960)
        )
        raw_vocab = self.open_vocab_edit.text().strip()
        if raw_vocab:
            vocab_list = []
            seen = set()
            for tok in raw_vocab.split(","):
                item = " ".join(tok.strip().split())
                if item and item.lower() not in seen:
                    seen.add(item.lower())
                    vocab_list.append(item)
        else:
            vocab_list = []
        frame_skip = self.skip_slider.value()
        yolo_conf = self.yolo_conf_slider.value() / 100.0
        face_sim = self.tol_slider.value() / 100.0

        config.update_section("vision", {
            "camera_index": cam_idx,
            "yolo_model": yolo_model,
            "yolo_imgsz": yolo_imgsz,
            "open_vocab_classes": vocab_list,
            "inference_frame_skip": frame_skip,
            "yolo_conf_threshold": yolo_conf,
            "face_similarity_threshold": face_sim,
        })

        # Brain
        config.update_section("brain", {
            "model": self.brain_model_combo.currentData() or "auto",
            "resource_profile": self.brain_profile_combo.currentData() or "auto",
            "thinking_mode": self.brain_think_combo.currentData() or "auto",
            "num_ctx": int(self.brain_ctx_combo.currentData() or 2048),
            "memory_enabled": self.brain_memory_check.isChecked(),
            "offline_mode": self.brain_offline_check.isChecked(),
            "lazy_load_tts_when_muted": self.brain_lazy_tts_check.isChecked(),
            "allow_vision_vlm": self.brain_vlm_check.isChecked(),
        })

        # General
        auto_send = self.auto_send_check.isChecked()
        min_tray = self.tray_check.isChecked()

        config.update_section("general", {
            "auto_send": auto_send,
            "minimize_to_tray": min_tray
        })

        # Notify parent
        self.settings_applied.emit(config.config)
        self.accept()
