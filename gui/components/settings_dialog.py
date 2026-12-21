import os
import glob
import json
from PyQt6.QtWidgets import (
    QDialog, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel,
    QPushButton, QTabWidget, QComboBox, QSlider, QSpinBox,
    QCheckBox, QFileDialog, QFrame, QMessageBox, QLineEdit, QScrollArea
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QCursor
from config_manager import config, DEFAULT_CONFIG
from gui.styles import (
    COLOR_BG,
    COLOR_ERROR,
    COLOR_OFFLINE,
    COLOR_ON_PRIMARY,
    COLOR_PRIMARY,
    COLOR_PRIMARY_HOVER,
    COLOR_SURFACE,
    COLOR_TEXT_MUTED,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    FONT_DISPLAY,
    FONT_MONO,
)


def _is_whisper_model_cached_fast(model_size: str, models_dir: str) -> bool:
    """Pure-stdlib check for a cached Faster-Whisper snapshot without importing ML stacks."""
    if not model_size or not os.path.isdir(models_dir):
        return False
    direct = os.path.join(models_dir, model_size, "model.bin")
    if os.path.isfile(direct):
        return True
    slug = f"models--Systran--faster-whisper-{model_size}"
    alt_slug = f"models--mobiuslabsgmbh--faster-whisper-{model_size}"
    for folder in (slug, alt_slug):
        snaps = os.path.join(models_dir, folder, "snapshots")
        if os.path.isdir(snaps):
            for rev in os.listdir(snaps):
                if os.path.isfile(os.path.join(snaps, rev, "model.bin")):
                    return True
    return False


class _OllamaModelsProbe(QThread):
    """Background probe fetching installed Ollama model tags without stalling Settings open."""

    models_ready = pyqtSignal(list)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)

    def run(self) -> None:
        installed: list[str] = []
        try:
            from brain.ollama_client import OllamaClient

            url = str(config.get("brain", "ollama_url", "http://127.0.0.1:11434"))
            cli = OllamaClient(base_url=url)
            try:
                installed = list(cli.list_models() or [])
            finally:
                cli.close()
        except Exception:
            installed = []
        self.models_ready.emit(installed)


class SettingsDialog(QDialog):
    settings_applied = pyqtSignal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Dhatri — Preferences & Hardware Settings")
        self.resize(680, 680)
        self.setMinimumSize(580, 520)
        self._ollama_probe: _OllamaModelsProbe | None = None

        self.setStyleSheet(f"""
            QDialog {{
                background-color: {COLOR_BG};
                border: 1px solid rgba(56, 189, 248, 0.25);
                border-radius: 2px;
            }}
            QTabWidget::pane {{
                border: 1px solid rgba(255, 255, 255, 0.08);
                background-color: {COLOR_SURFACE};
                border-radius: 2px;
                padding: 4px;
            }}
            QTabBar::tab {{
                background: rgba(14, 18, 26, 0.7);
                color: {COLOR_TEXT_MUTED};
                padding: 8px 16px;
                border-top-left-radius: 2px;
                border-top-right-radius: 2px;
                margin-right: 4px;
                font-family: {FONT_MONO};
                font-weight: 600;
                font-size: 11px;
                letter-spacing: 0.8px;
            }}
            QTabBar::tab:selected {{
                background: {COLOR_SURFACE};
                color: {COLOR_PRIMARY};
                border: 1px solid rgba(56, 189, 248, 0.45);
                border-bottom: 2px solid {COLOR_PRIMARY};
            }}
            QScrollArea {{
                background: transparent;
                border: none;
            }}
            QWidget#settingsScrollBody {{
                background: transparent;
            }}
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 16)
        layout.setSpacing(12)

        # Header Title
        title_box = QHBoxLayout()
        title_lbl = QLabel("DHATRI // SYSTEM CONFIGURATION")
        title_lbl.setStyleSheet(
            f"font-family: {FONT_DISPLAY}; font-size: 15px; font-weight: 700; "
            f"letter-spacing: 2px; color: {COLOR_PRIMARY};"
        )
        title_box.addWidget(title_lbl)
        title_box.addStretch(1)
        layout.addLayout(title_box)

        # Tabs (each wrapped in QScrollArea so zero controls are ever squashed)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, stretch=1)

        self.audio_tab = self._create_audio_tab()
        self.tabs.addTab(self._wrap_scroll(self.audio_tab), "AUDIO")

        self.voice_tab = self._create_voice_tab()
        self.tabs.addTab(self._wrap_scroll(self.voice_tab), "VOICE")

        self.vision_tab = self._create_vision_tab()
        self.tabs.addTab(self._wrap_scroll(self.vision_tab), "VISION")

        self.brain_tab = self._create_brain_tab()
        self.tabs.addTab(self._wrap_scroll(self.brain_tab), "BRAIN")

        self.general_tab = self._create_general_tab()
        self.tabs.addTab(self._wrap_scroll(self.general_tab), "GENERAL")

        # Bottom Buttons
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(10)

        reset_btn = QPushButton("RESET DEFAULTS")
        reset_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        reset_btn.setStyleSheet(
            f"QPushButton {{ background: rgba(255, 255, 255, 0.04); color: {COLOR_TEXT_SECONDARY}; "
            f"border: 1px solid rgba(255, 255, 255, 0.12); border-radius: 2px; padding: 7px 14px; "
            f"font-family: {FONT_MONO}; font-size: 11px; font-weight: 600; }}"
            f"QPushButton:hover {{ color: {COLOR_ERROR}; border-color: {COLOR_ERROR}; }}"
        )
        reset_btn.clicked.connect(self._reset_defaults)
        btn_layout.addWidget(reset_btn)

        btn_layout.addStretch(1)

        cancel_btn = QPushButton("CANCEL")
        cancel_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        cancel_btn.setStyleSheet(
            f"QPushButton {{ background: rgba(255, 255, 255, 0.04); color: {COLOR_TEXT_SECONDARY}; "
            f"border: 1px solid rgba(255, 255, 255, 0.12); border-radius: 2px; padding: 7px 16px; "
            f"font-family: {FONT_MONO}; font-size: 11px; font-weight: 600; }}"
            f"QPushButton:hover {{ color: {COLOR_TEXT_PRIMARY}; border-color: rgba(56, 189, 248, 0.45); }}"
        )
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(cancel_btn)

        save_btn = QPushButton("SAVE && APPLY")
        save_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        save_btn.setStyleSheet(
            f"QPushButton {{ background: {COLOR_PRIMARY}; color: {COLOR_ON_PRIMARY}; "
            f"font-family: {FONT_MONO}; font-size: 11px; font-weight: 700; letter-spacing: 1px; "
            f"border-radius: 2px; padding: 7px 20px; border: none; }}"
            f"QPushButton:hover {{ background: {COLOR_PRIMARY_HOVER}; }}"
        )
        save_btn.clicked.connect(self._save_and_apply)
        btn_layout.addWidget(save_btn)

        layout.addLayout(btn_layout)
        self._start_ollama_probe()

    @staticmethod
    def _wrap_scroll(content: QWidget) -> QScrollArea:
        content.setObjectName("settingsScrollBody")
        if content.layout() is not None:
            content.layout().setContentsMargins(14, 14, 18, 16)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(content)
        return scroll

    def _start_ollama_probe(self) -> None:
        probe = _OllamaModelsProbe()
        self._ollama_probe = probe
        probe.models_ready.connect(self._on_ollama_models_ready)
        probe.finished.connect(probe.deleteLater)
        probe.start()

    def _on_ollama_models_ready(self, installed: list) -> None:
        if not installed:
            self.ollama_probe_lbl.setText("Ollama unreachable — showing presets.")
            self.ollama_probe_lbl.setStyleSheet(f"color: {COLOR_OFFLINE}; font-size: 11px;")
            return
        cur_data = self.brain_model_combo.currentData()
        existing = {
            self.brain_model_combo.itemData(i)
            for i in range(self.brain_model_combo.count())
        }
        for i in range(self.brain_model_combo.count()):
            data = self.brain_model_combo.itemData(i)
            if data and data != "auto" and data in installed:
                base = str(data)
                self.brain_model_combo.setItemText(i, f"{base} [Installed]")
        for m in installed:
            if m not in existing and "embed" not in m.lower():
                self.brain_model_combo.addItem(f"{m} [Installed]", m)
        idx = self.brain_model_combo.findData(cur_data)
        if idx >= 0:
            self.brain_model_combo.setCurrentIndex(idx)
        self.ollama_probe_lbl.setText(f"Detected {len(installed)} installed Ollama model(s).")
        self.ollama_probe_lbl.setStyleSheet(f"color: {COLOR_PRIMARY}; font-size: 11px;")

    def done(self, result: int) -> None:
        probe = self._ollama_probe
        if probe is not None and probe.isRunning():
            try:
                probe.models_ready.disconnect(self._on_ollama_models_ready)
            except Exception:
                pass
            probe.wait(100)
        self._ollama_probe = None
        super().done(result)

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
        def _cache_tag(model_name: str) -> str:
            return " [Cached]" if _is_whisper_model_cached_fast(model_name, models_dir) else " [Download Needed]"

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
            "Boost Gen-Z / Internet Slang && Tenglish Vocabulary (Hotwords + Prompt)"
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

        browse_btn = QPushButton("Browse...")
        browse_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        browse_btn.setStyleSheet(
            f"QPushButton {{ padding: 6px 12px; background: rgba(56, 189, 248, 0.10); "
            f"color: {COLOR_PRIMARY}; border: 1px solid rgba(56, 189, 248, 0.35); border-radius: 2px; }}"
            f"QPushButton:hover {{ background: rgba(56, 189, 248, 0.22); color: {COLOR_TEXT_PRIMARY}; }}"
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

        # Minimal Live Feed & Playback Controls
        playback_row = QHBoxLayout()
        self.cam_backend_combo = QComboBox()
        self.cam_backend_combo.addItem("Backend: Auto (MSMF → DSHOW)", "auto")
        self.cam_backend_combo.addItem("Backend: MSMF (Fast 30 FPS)", "msmf")
        self.cam_backend_combo.addItem("Backend: DSHOW (Legacy USB)", "dshow")
        cb_idx = self.cam_backend_combo.findData(config.get("vision", "camera_backend", "auto"))
        if cb_idx >= 0:
            self.cam_backend_combo.setCurrentIndex(cb_idx)
        playback_row.addWidget(self.cam_backend_combo, stretch=1)

        self.fit_mode_combo = QComboBox()
        self.fit_mode_combo.addItem("Fit: Contain", "contain")
        self.fit_mode_combo.addItem("Fit: Cover", "cover")
        fm_i = self.fit_mode_combo.findData(config.get("vision", "fit_mode", "contain"))
        if fm_i >= 0:
            self.fit_mode_combo.setCurrentIndex(fm_i)
        playback_row.addWidget(self.fit_mode_combo)

        self.overlay_style_combo = QComboBox()
        self.overlay_style_combo.addItem("Overlay: HUD", "hud")
        self.overlay_style_combo.addItem("Overlay: Minimal", "minimal")
        self.overlay_style_combo.addItem("Overlay: Clean", "clean")
        ov_i = self.overlay_style_combo.findData(config.get("vision", "overlay_style", "hud"))
        if ov_i >= 0:
            self.overlay_style_combo.setCurrentIndex(ov_i)
        playback_row.addWidget(self.overlay_style_combo)
        vbox.addLayout(playback_row)

        display_flags_row = QHBoxLayout()
        self.mirror_feed_check = QCheckBox("Mirror Live Preview")
        self.mirror_feed_check.setChecked(bool(config.get("vision", "mirror_feed", True)))
        display_flags_row.addWidget(self.mirror_feed_check)

        self.display_enhance_combo = QComboBox()
        self.display_enhance_combo.addItem("Polish: None", "none")
        self.display_enhance_combo.addItem("Polish: Crisp", "crisp")
        self.display_enhance_combo.addItem("Polish: Low-Light Lift", "low_light")
        de_i = self.display_enhance_combo.findData(config.get("vision", "display_enhance", "none"))
        if de_i >= 0:
            self.display_enhance_combo.setCurrentIndex(de_i)
        display_flags_row.addWidget(self.display_enhance_combo)
        display_flags_row.addStretch(1)
        vbox.addLayout(display_flags_row)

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
        self.prefill_vocab_btn.clicked.connect(self._prefill_open_vocab_preset)
        vocab_row.addWidget(self.prefill_vocab_btn)

        self.clear_vocab_btn = QPushButton("Reset")
        self.clear_vocab_btn.setToolTip("Revert to built-in 55-class preset")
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

        # Face Recognition Similarity Threshold (ArcFace / LVFace / AdaFace Cosine)
        raw_sim = config.get("vision", "face_similarity_threshold", None)
        sim_val = float(raw_sim) if raw_sim is not None else 0.32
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

        # Face Recognition Backbone & Cascade Verifier
        vbox.addWidget(QLabel("<b>Face Recognition Backbone (100% Offline):</b>"))
        self.face_model_combo = QComboBox()
        for label, val in (
            ("Auto — Best Installed (LVFace-B ViT recommended)", "auto"),
            ("LVFace-B ViT (Glint360K, MIT — SOTA 97.7% IJB-C)", "lvface_b"),
            ("AdaFace-IR101 (WebFace12M — Best Blurry/Distant)", "adaface_ir_101"),
            ("ArcFace-R100 (antelopev2 / Glint360K)", "glintr100"),
            ("ArcFace-R50 (buffalo_l — Fastest CPU Baseline)", "arcface_w600k_r50"),
        ):
            self.face_model_combo.addItem(label, val)
        fm_idx = self.face_model_combo.findData(config.get("vision", "face_model", "auto"))
        if fm_idx >= 0:
            self.face_model_combo.setCurrentIndex(fm_idx)
        vbox.addWidget(self.face_model_combo)

        face_opts_row = QHBoxLayout()
        self.face_det_combo = QComboBox()
        self.face_det_combo.addItem("SCRFD-10GF (Fast)", "det_10g.onnx")
        self.face_det_combo.addItem("SCRFD-34GF (Max Small-Face)", "det_34g.onnx")
        fd_idx = self.face_det_combo.findData(config.get("vision", "face_det_model", "det_10g.onnx"))
        if fd_idx >= 0:
            self.face_det_combo.setCurrentIndex(fd_idx)
        face_opts_row.addWidget(self.face_det_combo, stretch=1)

        self.face_provider_combo = QComboBox()
        self.face_provider_combo.addItem("Auto Provider", "auto")
        self.face_provider_combo.addItem("CPU (6T Tuned)", "cpu")
        self.face_provider_combo.addItem("OpenVINO (0 VRAM)", "openvino")
        fp_idx = self.face_provider_combo.findData(
            config.get("vision", "face_execution_provider", "auto")
        )
        if fp_idx >= 0:
            self.face_provider_combo.setCurrentIndex(fp_idx)
        face_opts_row.addWidget(self.face_provider_combo, stretch=1)
        vbox.addLayout(face_opts_row)

        flags_row = QHBoxLayout()
        self.face_cascade_check = QCheckBox("Dual-Model Cascade Verifier")
        self.face_cascade_check.setChecked(
            str(config.get("vision", "secondary_face_model", "auto")).lower() not in ("", "none")
        )
        flags_row.addWidget(self.face_cascade_check)

        self.face_liveness_check = QCheckBox("Anti-Spoofing (MiniFASNet)")
        self.face_liveness_check.setChecked(bool(config.get("vision", "face_enable_liveness", False)))
        flags_row.addWidget(self.face_liveness_check)

        self.adaptive_skip_check = QCheckBox("Adaptive Idle Skip")
        self.adaptive_skip_check.setChecked(bool(config.get("vision", "adaptive_frame_skip", True)))
        flags_row.addWidget(self.adaptive_skip_check)
        vbox.addLayout(flags_row)

        # Face Enrollment Management
        face_mgr_row = QHBoxLayout()
        face_mgr_row.setSpacing(10)
        self.enroll_faces_btn = QPushButton("Enroll / Manage Known Faces...")
        self.enroll_faces_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.enroll_faces_btn.setStyleSheet(
            f"QPushButton {{ background: rgba(56, 189, 248, 0.12); color: {COLOR_PRIMARY}; "
            f"border: 1px solid rgba(56, 189, 248, 0.40); border-radius: 2px; "
            f"padding: 7px 14px; font-weight: 600; }}"
            f"QPushButton:hover {{ background: rgba(56, 189, 248, 0.24); color: #ffffff; }}"
        )
        self.enroll_faces_btn.clicked.connect(self._open_face_enrollment)
        face_mgr_row.addWidget(self.enroll_faces_btn)

        self.enrolled_count_lbl = QLabel(self._format_known_faces_summary())
        self.enrolled_count_lbl.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY}; font-size: 12px;")
        face_mgr_row.addWidget(self.enrolled_count_lbl)
        face_mgr_row.addStretch(1)
        vbox.addLayout(face_mgr_row)

        battery_tip = QLabel(
            "Tip: YOLOE-26m detects 55+ everyday objects (glasses, mugs, headphones, keys) "
            "with 0 MB CLIP VRAM via CPU-cached text embeddings; face recognition runs on CPU."
        )
        battery_tip.setWordWrap(True)
        battery_tip.setStyleSheet(
            f"background: rgba(56, 189, 248, 0.06); border: 1px solid rgba(56, 189, 248, 0.22); "
            f"border-radius: 2px; padding: 8px 10px; color: {COLOR_TEXT_SECONDARY}; font-size: 11px;"
        )
        vbox.addWidget(battery_tip)

        vbox.addStretch(1)
        return tab

    def _create_brain_tab(self) -> QWidget:
        tab = QWidget()
        vbox = QVBoxLayout(tab)
        vbox.setSpacing(12)

        # Model Selection (populated asynchronously so dialog opens instantly)
        vbox.addWidget(QLabel("<b>Ollama Local Clerk Model:</b>"))
        self.brain_model_combo = QComboBox()
        self.brain_model_combo.addItem(
            "Auto (Hardware-Adaptive — fits 4 GB VRAM)", "auto"
        )
        known_choices = ["qwen3.5:2b", "qwen3:1.7b", "qwen2.5:3b", "qwen3:4b", "qwen2.5:1.5b"]
        for m in known_choices:
            self.brain_model_combo.addItem(m, m)

        saved_model = str(config.get("brain", "model", "auto") or "auto")
        m_idx = self.brain_model_combo.findData(saved_model)
        if m_idx < 0:
            self.brain_model_combo.addItem(saved_model, saved_model)
            m_idx = self.brain_model_combo.count() - 1
        self.brain_model_combo.setCurrentIndex(m_idx)
        vbox.addWidget(self.brain_model_combo)

        self.ollama_probe_lbl = QLabel("Checking installed Ollama models...")
        self.ollama_probe_lbl.setStyleSheet(f"color: {COLOR_TEXT_MUTED}; font-size: 11px;")
        vbox.addWidget(self.ollama_probe_lbl)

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
            "Enable Local SQLite Memory (FTS5 + sqlite-vec)"
        )
        self.brain_memory_check.setChecked(bool(config.get("brain", "memory_enabled", True)))
        vbox.addWidget(self.brain_memory_check)

        self.brain_offline_check = QCheckBox(
            "Strict Offline Mode (Disable Air-Gapped Cloud Thinker calls)"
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

        # Master Identity & Owner Password Guard
        master_hdr = QLabel("<b>Master Identity &amp; Owner Password Guard:</b>")
        vbox.addWidget(master_hdr)

        self.master_guard_check = QCheckBox(
            "Enable Master Privacy Guard (fail-closed unless Hardik is alone or password verified)"
        )
        self.master_guard_check.setChecked(bool(config.get("brain", "master_guard_enabled", True)))
        vbox.addWidget(self.master_guard_check)

        m_row = QHBoxLayout()
        m_row.setSpacing(8)
        m_name_col = QVBoxLayout()
        m_name_col.addWidget(QLabel("Master Name:"))
        self.master_name_edit = QLineEdit(str(config.get("brain", "master_name", "Hardik") or "Hardik"))
        m_name_col.addWidget(self.master_name_edit)
        m_row.addLayout(m_name_col, stretch=1)

        m_face_col = QVBoxLayout()
        m_face_col.addWidget(QLabel("Enrolled Face Label:"))
        self.master_face_combo = QComboBox()
        self.master_face_combo.setEditable(True)
        known_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "vision_microservice", "known_faces")
        )
        face_names: list[str] = []
        if os.path.isdir(known_root):
            face_names = sorted(
                d for d in os.listdir(known_root)
                if os.path.isdir(os.path.join(known_root, d))
            )
        saved_face = str(config.get("brain", "master_face_label", "Hardik") or "Hardik")
        if saved_face not in face_names:
            face_names.insert(0, saved_face)
        for fn in face_names:
            self.master_face_combo.addItem(fn, fn)
        self.master_face_combo.setCurrentText(saved_face)
        m_face_col.addWidget(self.master_face_combo)
        m_row.addLayout(m_face_col, stretch=1)
        vbox.addLayout(m_row)

        ttl_row = QHBoxLayout()
        ttl_row.setSpacing(8)
        u_col = QVBoxLayout()
        u_col.addWidget(QLabel("Camera-Off Unlock TTL (sec):"))
        self.master_unlock_ttl_spin = QSpinBox()
        self.master_unlock_ttl_spin.setRange(30, 3600)
        self.master_unlock_ttl_spin.setValue(int(config.get("brain", "master_unlock_ttl_seconds", 300)))
        u_col.addWidget(self.master_unlock_ttl_spin)
        ttl_row.addLayout(u_col, stretch=1)

        r_col = QVBoxLayout()
        r_col.addWidget(QLabel("Room Override TTL (sec):"))
        self.master_room_ttl_spin = QSpinBox()
        self.master_room_ttl_spin.setRange(30, 900)
        self.master_room_ttl_spin.setValue(int(config.get("brain", "master_room_override_ttl_seconds", 120)))
        r_col.addWidget(self.master_room_ttl_spin)
        ttl_row.addLayout(r_col, stretch=1)
        vbox.addLayout(ttl_row)

        self.master_multi_person_check = QCheckBox(
            "Block when multiple people are in frame (YOLO person count > 1)"
        )
        self.master_multi_person_check.setChecked(
            bool(config.get("brain", "master_block_multi_person", True))
        )
        vbox.addWidget(self.master_multi_person_check)

        pw_row = QHBoxLayout()
        pw_row.setSpacing(8)
        self._clear_master_password_requested = False
        pw_set = bool(str(config.get("brain", "master_password_hash", "") or "").strip())
        self.master_pw_edit = QLineEdit()
        self.master_pw_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.master_pw_edit.setPlaceholderText(
            "New password (leave blank to keep current)" if pw_set else "Set owner password (min 4 chars)"
        )
        pw_row.addWidget(self.master_pw_edit, stretch=1)

        self.master_pw_confirm_edit = QLineEdit()
        self.master_pw_confirm_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.master_pw_confirm_edit.setPlaceholderText("Confirm password")
        pw_row.addWidget(self.master_pw_confirm_edit, stretch=1)

        clear_pw_btn = QPushButton("Clear")
        clear_pw_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        clear_pw_btn.setToolTip("Remove saved owner password hash on Save")
        clear_pw_btn.clicked.connect(self._mark_clear_master_password)
        pw_row.addWidget(clear_pw_btn)
        vbox.addLayout(pw_row)

        pw_tip = QLabel(
            "Tip: Only a salted PBKDF2 hash is stored in config.json. Keep Vision "
            "Anti-Spoofing (MiniFASNet) enabled under Settings → Vision to block photo spoofing."
        )
        pw_tip.setWordWrap(True)
        pw_tip.setStyleSheet("color: #94a3b8; font-size: 11px;")
        vbox.addWidget(pw_tip)

        # Memory & Learnings Reset Controls
        mem_row = QHBoxLayout()
        clear_mem_btn = QPushButton("Clear Stored Memories")
        clear_mem_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        clear_mem_btn.setStyleSheet(
            f"QPushButton {{ background: rgba(248, 113, 113, 0.12); color: {COLOR_ERROR}; "
            f"border: 1px solid rgba(248, 113, 113, 0.35); border-radius: 2px; padding: 6px 12px; }}"
            f"QPushButton:hover {{ background: rgba(248, 113, 113, 0.24); color: #ffffff; }}"
        )
        clear_mem_btn.clicked.connect(self._clear_brain_episodic_memory)
        mem_row.addWidget(clear_mem_btn)

        clear_learn_btn = QPushButton("Reset Learned Rules")
        clear_learn_btn.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        clear_learn_btn.clicked.connect(self._clear_brain_learnings)
        mem_row.addWidget(clear_learn_btn)
        mem_row.addStretch(1)
        vbox.addLayout(mem_row)

        vbox.addStretch(1)
        return tab

    def _mark_clear_master_password(self):
        self._clear_master_password_requested = True
        self.master_pw_edit.clear()
        self.master_pw_confirm_edit.clear()
        self.master_pw_edit.setPlaceholderText("Password will be cleared on Save")

    def _clear_brain_episodic_memory(self):
        reply = QMessageBox.question(
            self,
            "Clear Local Memory",
            "Delete all stored SQLite local memories?",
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
        shortcut_card.setObjectName("shortcutCard")
        shortcut_card.setStyleSheet(
            "QFrame#shortcutCard { background: rgba(255, 255, 255, 0.03); "
            "border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 2px; }"
        )
        sc_layout = QVBoxLayout(shortcut_card)
        sc_layout.setContentsMargins(14, 12, 14, 12)
        sc_layout.setSpacing(10)

        sc_hdr = QLabel("KEYBOARD SHORTCUTS REFERENCE")
        sc_hdr.setStyleSheet(
            f"font-family: {FONT_MONO}; font-size: 10px; font-weight: 700; "
            f"letter-spacing: 1.4px; color: {COLOR_PRIMARY}; border: none;"
        )
        sc_layout.addWidget(sc_hdr)

        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(8)
        shortcuts = [
            ("Ctrl + Space", "Toggle microphone wake word listening"),
            ("Ctrl + Shift + Space", "Push-to-Talk (skip wake word, listen now)"),
            ("Ctrl + Shift + V", "Toggle live camera Vision HUD"),
            ("Ctrl + M", "Toggle voice output mute"),
            ("Escape", "Interrupt speech or return to Core view"),
            ("Ctrl + L", "Clear conversation history"),
            ("Ctrl + ,", "Open Settings dialog"),
            ("F1 / Ctrl + I", "Open Biocomponent Diagnostics"),
        ]
        for row_idx, (key, desc) in enumerate(shortcuts):
            k_lbl = QLabel(key)
            k_lbl.setStyleSheet(
                f"font-family: {FONT_MONO}; font-size: 11px; color: {COLOR_PRIMARY}; "
                f"background: rgba(56, 189, 248, 0.08); border: 1px solid rgba(56, 189, 248, 0.25); "
                f"border-radius: 2px; padding: 3px 8px;"
            )
            grid.addWidget(k_lbl, row_idx, 0)

            d_lbl = QLabel(desc)
            d_lbl.setStyleSheet(f"color: {COLOR_TEXT_SECONDARY}; font-size: 12px; border: none;")
            grid.addWidget(d_lbl, row_idx, 1)
        grid.setColumnStretch(1, 1)
        sc_layout.addLayout(grid)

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
            "camera_backend": self.cam_backend_combo.currentData() or "auto",
            "mirror_feed": self.mirror_feed_check.isChecked(),
            "fit_mode": self.fit_mode_combo.currentData() or "contain",
            "display_enhance": self.display_enhance_combo.currentData() or "none",
            "overlay_style": self.overlay_style_combo.currentData() or "hud",
            "yolo_model": yolo_model,
            "yolo_imgsz": yolo_imgsz,
            "open_vocab_classes": vocab_list,
            "inference_frame_skip": frame_skip,
            "adaptive_frame_skip": self.adaptive_skip_check.isChecked(),
            "yolo_conf_threshold": yolo_conf,
            "face_model": self.face_model_combo.currentData() or "auto",
            "secondary_face_model": "auto" if self.face_cascade_check.isChecked() else "none",
            "face_det_model": self.face_det_combo.currentData() or "det_10g.onnx",
            "face_execution_provider": self.face_provider_combo.currentData() or "auto",
            "face_enable_liveness": self.face_liveness_check.isChecked(),
            "face_similarity_threshold": face_sim,
        })

        # Brain
        master_pw_hash = str(config.get("brain", "master_password_hash", "") or "").strip()
        new_pw = self.master_pw_edit.text()
        confirm_pw = self.master_pw_confirm_edit.text()
        if new_pw or confirm_pw:
            if new_pw != confirm_pw:
                QMessageBox.warning(
                    self,
                    "Password Mismatch",
                    "The new owner password and confirmation do not match.",
                )
                return
            try:
                from brain.master_guard import hash_password

                master_pw_hash = hash_password(new_pw)
            except ValueError as exc:
                QMessageBox.warning(self, "Invalid Password", str(exc))
                return
        elif getattr(self, "_clear_master_password_requested", False):
            master_pw_hash = ""
        self.master_pw_edit.clear()
        self.master_pw_confirm_edit.clear()

        master_name = self.master_name_edit.text().strip() or "Hardik"
        master_face = self.master_face_combo.currentText().strip() or master_name

        config.update_section("brain", {
            "model": self.brain_model_combo.currentData() or "auto",
            "resource_profile": self.brain_profile_combo.currentData() or "auto",
            "thinking_mode": self.brain_think_combo.currentData() or "auto",
            "num_ctx": int(self.brain_ctx_combo.currentData() or 2048),
            "memory_enabled": self.brain_memory_check.isChecked(),
            "offline_mode": self.brain_offline_check.isChecked(),
            "lazy_load_tts_when_muted": self.brain_lazy_tts_check.isChecked(),
            "allow_vision_vlm": self.brain_vlm_check.isChecked(),
            "master_guard_enabled": self.master_guard_check.isChecked(),
            "master_name": master_name,
            "master_face_label": master_face,
            "master_password_hash": master_pw_hash,
            "master_unlock_ttl_seconds": int(self.master_unlock_ttl_spin.value()),
            "master_room_override_ttl_seconds": int(self.master_room_ttl_spin.value()),
            "master_block_multi_person": self.master_multi_person_check.isChecked(),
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
