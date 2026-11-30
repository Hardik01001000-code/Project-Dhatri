from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QSystemTrayIcon, QMenu, QStyle
)
from PyQt6.QtCore import pyqtSlot, QTimer
from PyQt6.QtGui import QKeySequence, QShortcut, QAction

from gui.styles import DARK_THEME_QSS
from gui.components.header_bar import HeaderBar
from gui.components.chat_view import ChatView
from gui.components.input_bar import InputBar
from gui.components.vision_panel import VisionPanel
from gui.components.diagnostics_dialog import DiagnosticsDialog
from gui.components.settings_dialog import SettingsDialog
from gui.components.visualizer_overlay import VisualizerOverlay
from gui.threads.listen_thread import ListenThread
from gui.threads.speak_thread import SpeakThread
from gui.threads.video_thread import VideoThread
from gui.threads.brain_thread import BrainThread
from gui.vision_window import VisionWindow
from config_manager import config

class MainWindow(QMainWindow):
    """
    Upgraded, modern, cyber-minimalist desktop interface for Project Dhatri.
    Features:
      - Reactive AI Orb & Header status indicators
      - Acoustic echo mitigation (mic gating while AI is speaking)
      - Instant voice speech interruption (Escape key & wake-word barge-in)
      - Integrated collapsible Camera HUD & detachable Vision Window
      - Modern chat bubbles with suggestion chips & markdown typography
      - Floating capsule input bar with Enter-to-send and hands-free voice mode
      - Preferences & Device Configuration modal (Ctrl+,)
      - System Tray background companion integration
      - Non-blocking LLM inference via BrainThread with sentence-pipelined TTS
    """
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Project Dhatri — Multi-Modal Offline AI")
        self.resize(1180, 820)
        self.setMinimumSize(850, 600)
        self._is_force_quitting = False

        # Apply dark theme design system
        self.setStyleSheet(DARK_THEME_QSS)

        # Central Root Container
        self.central_widget = QWidget()
        self.central_widget.setObjectName("centralWidget")
        self.setCentralWidget(self.central_widget)

        root_layout = QVBoxLayout(self.central_widget)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # 1. Sleek Navigation & Header Bar
        self.header_bar = HeaderBar()
        self.header_bar.vision_toggled.connect(self.toggle_vision)
        self.header_bar.listen_toggled.connect(self.toggle_listen)
        self.header_bar.mute_toggled.connect(self.toggle_mute)
        self.header_bar.clear_chat_clicked.connect(self.handle_clear_chat)
        self.header_bar.diagnostics_clicked.connect(self.show_diagnostics)
        self.header_bar.settings_clicked.connect(self.show_settings)
        root_layout.addWidget(self.header_bar)

        # 2. Main Content Splitter / Workspace (Chat + Integrated Vision)
        self.content_container = QWidget()
        content_layout = QHBoxLayout(self.content_container)
        content_layout.setContentsMargins(16, 12, 16, 8)
        content_layout.setSpacing(14)

        # Left Column: Chat Area
        self.chat_view = ChatView()
        self.chat_view.suggestion_clicked.connect(self.handle_suggestion_clicked)
        content_layout.addWidget(self.chat_view, stretch=1)

        # Right Column: Integrated Vision HUD Panel
        self.vision_panel = VisionPanel()
        self.vision_panel.detach_requested.connect(self.pop_out_vision)
        self.vision_panel.enroll_faces_requested.connect(self.show_face_enrollment)
        self.vision_panel.close_requested.connect(self._on_vision_panel_closed)
        self.vision_panel.hide()  # Hidden by default
        content_layout.addWidget(self.vision_panel, stretch=0)

        root_layout.addWidget(self.content_container, stretch=1)

        # 3. Bottom Capsule Input Bar
        self.input_bar = InputBar()
        self.input_bar.send_requested.connect(self.handle_user_prompt)
        
        # Sync Auto-Send state from config
        if not config.get("general", "auto_send", True):
            self.input_bar.auto_send_btn.setChecked(False)

        root_layout.addWidget(self.input_bar)

        # 4. Subtle Ambient Visualizer Overlay (draws non-intrusive sound ripples)
        self.visualizer = VisualizerOverlay(self.chat_view)
        self.visualizer.hide()

        # Keyboard Shortcuts
        self._setup_shortcuts()

        # System Tray Integration
        self._setup_tray_icon()

        # Subsystems & Background Threads
        self.vision_window = None
        self.video_thread = None
        self._active_vision_cam = config.get("vision", "camera_index", 0)
        self._active_vision_model = config.get("vision", "yolo_model", "yoloe-26m-seg.pt")
        self.listen_thread = None
        self.current_listen_state = "WAKEWORD"
        self._active_brain_req_id = 0

        # Initialize and launch Brain Thread (non-blocking LLM inference)
        self.brain_thread = BrainThread()
        self.brain_thread.request_token.connect(self._on_brain_token)
        self.brain_thread.request_sentence.connect(self._on_brain_sentence)
        self.brain_thread.request_complete.connect(self._on_brain_response_complete)
        self.brain_thread.request_cancelled.connect(self._on_brain_cancelled)
        self.brain_thread.request_error.connect(self._on_brain_error)
        self.brain_thread.start()

        # Initialize and launch Speak Thread
        self.speak_thread = SpeakThread()
        self.speak_thread.speaking_started.connect(self._on_speaking_started)
        self.speak_thread.speaking_finished.connect(self._on_speaking_finished)
        self.speak_thread.start()
        if self.speak_thread.is_muted:
            self.header_bar.set_mute_checked(True)

        # Start listening by default (hands-free wake word armed)
        self.start_listen()

    def _setup_shortcuts(self):
        # Ctrl+Shift+V: Toggle Vision (Ctrl+V reserved for system clipboard paste)
        QShortcut(QKeySequence("Ctrl+Shift+V"), self, activated=lambda: self.header_bar.vision_btn.toggle())
        # Ctrl+Space: Toggle Microphone / Wake Word Listening
        QShortcut(QKeySequence("Ctrl+Space"), self, activated=lambda: self.header_bar.listen_btn.toggle())
        # Ctrl+M: Toggle Mute
        QShortcut(QKeySequence("Ctrl+M"), self, activated=lambda: self.header_bar.mute_btn.toggle())
        # Ctrl+L: Clear Chat
        QShortcut(QKeySequence("Ctrl+L"), self, activated=self.handle_clear_chat)
        # Ctrl+, : Preferences / Settings
        QShortcut(QKeySequence("Ctrl+,"), self, activated=self.show_settings)
        # Escape: Instant Speech Interruption
        QShortcut(QKeySequence("Escape"), self, activated=self.handle_interrupt)
        # F1 or Ctrl+I: Diagnostics
        QShortcut(QKeySequence("F1"), self, activated=self.show_diagnostics)
        QShortcut(QKeySequence("Ctrl+I"), self, activated=self.show_diagnostics)

    def _setup_tray_icon(self):
        """Initializes the Windows notification area system tray icon and context menu."""
        if not QSystemTrayIcon.isSystemTrayAvailable():
            self.tray_icon = None
            return

        self.tray_icon = QSystemTrayIcon(self)
        tray_menu = QMenu()
        tray_menu.setStyleSheet("""
            QMenu {
                background-color: #0f172a;
                color: #e2e8f0;
                border: 1px solid rgba(255, 255, 255, 0.12);
                border-radius: 8px;
                padding: 6px;
            }
            QMenu::item {
                padding: 6px 20px;
                border-radius: 4px;
            }
            QMenu::item:selected {
                background-color: #4f46e5;
                color: #ffffff;
            }
        """)

        show_action = QAction("Open Dhatri", self)
        show_action.triggered.connect(self._restore_from_tray)
        tray_menu.addAction(show_action)

        mute_action = QAction("Toggle Voice Mute", self)
        mute_action.triggered.connect(lambda: self.header_bar.mute_btn.toggle())
        tray_menu.addAction(mute_action)

        settings_action = QAction("Settings...", self)
        settings_action.triggered.connect(self.show_settings)
        tray_menu.addAction(settings_action)

        faces_action = QAction("Enroll / Manage Faces...", self)
        faces_action.triggered.connect(self.show_face_enrollment)
        tray_menu.addAction(faces_action)

        diag_action = QAction("Diagnostics...", self)
        diag_action.triggered.connect(self.show_diagnostics)
        tray_menu.addAction(diag_action)

        tray_menu.addSeparator()

        quit_action = QAction("Exit Dhatri", self)
        quit_action.triggered.connect(self._force_quit)
        tray_menu.addAction(quit_action)

        self.tray_icon.setContextMenu(tray_menu)
        self.tray_icon.activated.connect(self._on_tray_activated)

        # Standard icon fallback if window icon is unset
        app_icon = self.windowIcon()
        if app_icon.isNull():
            app_icon = self.style().standardIcon(QStyle.StandardPixmap.SP_ComputerIcon)
        self.tray_icon.setIcon(app_icon)
        self.tray_icon.setToolTip("Project Dhatri — Multi-Modal Offline AI")
        self.tray_icon.show()

    def _on_tray_activated(self, reason):
        if reason in (QSystemTrayIcon.ActivationReason.Trigger, QSystemTrayIcon.ActivationReason.DoubleClick):
            self._restore_from_tray()

    def _restore_from_tray(self):
        self.showNormal()
        self.activateWindow()
        self.raise_()

    def _force_quit(self):
        self._is_force_quitting = True
        self.close()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.visualizer:
            self.visualizer.setGeometry(self.chat_view.rect())

    def _on_vision_panel_closed(self):
        """Handle vision panel close button — stops camera and unchecks header toggle."""
        self.header_bar.set_vision_checked(False)
        self.stop_vision()

    # --- Vision Microservice Controls ---
    def toggle_vision(self, checked: bool):
        if checked:
            self.start_vision()
        else:
            self.stop_vision()

    def start_vision(self):
        self._active_vision_cam = config.get("vision", "camera_index", 0)
        self._active_vision_model = config.get("vision", "yolo_model", "yoloe-26m-seg.pt")
        if self.vision_panel and hasattr(self.vision_panel, "refresh_model_tag"):
            self.vision_panel.refresh_model_tag()
        if not self.video_thread or not self.video_thread.isRunning():
            self.video_thread = VideoThread()
            self.video_thread.change_pixmap_signal.connect(self.vision_panel.update_image)
            self.video_thread.status_signal.connect(self.vision_panel.set_status_state)
            self.video_thread.error_signal.connect(self._on_vision_error)
            self.video_thread.start()

        if self.vision_window and self.vision_window.isVisible():
            self.vision_window.show()
        else:
            self.vision_panel.show()

        mode_label = (
            "YOLOE-26 Open-Vocab + ArcFace"
            if "yoloe" in str(self._active_vision_model).lower()
            else "YOLO26 + ArcFace"
        )
        self.chat_view.add_system_notice(f"Vision Camera Stream Active ({mode_label})", "👁️")

    @pyqtSlot(str)
    def _on_vision_error(self, message: str):
        self.chat_view.add_system_notice(f"Vision: {message}", "⚠️")

    def stop_vision(self):
        if self.vision_panel:
            self.vision_panel.hide()
            self.vision_panel.set_offline_state()

        if self.vision_window:
            self.vision_window.close()
            self.vision_window = None

        if self.video_thread:
            try:
                self.video_thread.change_pixmap_signal.disconnect()
                self.video_thread.status_signal.disconnect()
                self.video_thread.error_signal.disconnect()
            except Exception:
                pass
            if self.video_thread.isRunning():
                self.video_thread.stop()
            self.video_thread = None

    def pop_out_vision(self):
        if self.video_thread:
            try:
                self.video_thread.change_pixmap_signal.disconnect(self.vision_panel.update_image)
            except Exception:
                pass
        self.vision_panel.hide()
        if not self.vision_window:
            self.vision_window = VisionWindow(thread=self.video_thread)
            self.vision_window.window_closed.connect(self._on_vision_window_closed)
        self.vision_window.show()

    def _on_vision_window_closed(self):
        self.vision_window = None
        if self.header_bar.vision_btn.isChecked():
            self.vision_panel.show()
            if self.video_thread:
                try:
                    self.video_thread.change_pixmap_signal.disconnect(self.vision_panel.update_image)
                except Exception:
                    pass
                self.video_thread.change_pixmap_signal.connect(self.vision_panel.update_image)

    # --- Listening Microservice Controls ---
    def toggle_listen(self, checked: bool):
        if checked:
            self.start_listen()
            self.chat_view.add_system_notice("Microphone armed for wake word 'Dhatri'", "🎙️")
        else:
            self.stop_listen()
            self.chat_view.add_system_notice("Microphone listening stopped", "🔇")

    def start_listen(self):
        self.visualizer.show()
        self.visualizer.setGeometry(self.chat_view.rect())
        self.listen_thread = ListenThread()
        self.listen_thread.state_signal.connect(self.handle_listen_state)
        self.listen_thread.rms_signal.connect(self.handle_listen_rms)
        self.listen_thread.text_signal.connect(self.handle_transcription)
        self.listen_thread.error_signal.connect(self._on_listen_error)
        self.listen_thread.warn_signal.connect(self._on_listen_warn)
        self.listen_thread.missed_signal.connect(self._on_listen_missed)
        self.listen_thread.start()

    def stop_listen(self):
        self.visualizer.hide()
        self.current_listen_state = "STANDBY"
        self.header_bar.update_state("STANDBY")
        self.input_bar.update_audio_state("STANDBY")
        if self.listen_thread and self.listen_thread.isRunning():
            self.listen_thread.stop()
            self.listen_thread = None

    @pyqtSlot(str)
    def handle_listen_state(self, state: str):
        self.current_listen_state = state
        self.header_bar.update_state(state)
        self.input_bar.update_audio_state(state)
        self.visualizer.update_state(state)

        if state.upper() == "RECORDING":
            # Wake-word barge-in: If user speaks wake-word while AI is talking/thinking, stop immediately
            if self.speak_thread and self.speak_thread.is_speaking:
                self.speak_thread.interrupt()
                self.chat_view.add_system_notice("Wake word detected! Speech stopped.", "⏹️")
            if self.brain_thread:
                self._active_brain_req_id = self.brain_thread.cancel_current() + 1
                if self.chat_view.streaming_widget is not None:
                    self.chat_view.finish_ai_stream(self.chat_view._stream_buffer)
                else:
                    self.chat_view.hide_thinking()

            self.chat_view.add_system_notice("Wake word recognized! Listening to speech...", "🔴")
        elif state.upper() == "PROCESSING":
            self.chat_view.show_thinking()
        elif state.upper() in ["WAKEWORD", "STANDBY", "RECOVERING", "MIC_ERROR"]:
            self.chat_view.hide_thinking()

    @pyqtSlot(str)
    def _on_listen_error(self, message: str):
        self.chat_view.hide_thinking()
        self.chat_view.add_system_notice(f"Microphone: {message}", "⚠️")

    @pyqtSlot(str)
    def _on_listen_warn(self, message: str):
        self.chat_view.add_system_notice(message, "🎙️")

    @pyqtSlot()
    def _on_listen_missed(self):
        self.chat_view.add_system_notice("I didn't catch that — could you try again?", "🤔")

    @pyqtSlot(float)
    def handle_listen_rms(self, rms: float):
        self.header_bar.update_rms(rms)
        self.visualizer.update_rms(rms)

    @pyqtSlot(str)
    def handle_transcription(self, text: str):
        self.chat_view.hide_thinking()
        text = text.strip()
        if not text:
            return

        if self.input_bar.is_auto_send_enabled():
            self.handle_user_prompt(text)
        else:
            self.input_bar.set_input_text(text)

    # --- Speech Synthesis & Acoustic Echo Mitigation ---
    def toggle_mute(self, checked: bool):
        self.speak_thread.set_muted(checked)
        if checked:
            self.chat_view.add_system_notice("Voice synthesis muted", "🔇")
        else:
            self.chat_view.add_system_notice("Voice synthesis enabled", "🔊")

    @pyqtSlot()
    def _on_speaking_started(self):
        self.header_bar.update_state("SPEAKING")
        self.visualizer.update_state("SPEAKING")
        
        # Acoustic Echo Mitigation: Mute microphone stream while speaker audio is playing
        if self.listen_thread:
            self.listen_thread.set_echo_mute(True)

    @pyqtSlot()
    def _on_speaking_finished(self):
        self.header_bar.update_state(self.current_listen_state)
        self.visualizer.update_state(self.current_listen_state)

        # Re-arm microphone after a 250ms delay to let laptop room reverb/echo fully dissipate
        # Only unmute if Dhatri is NOT still speaking (pipelined TTS race condition guard)
        def _safe_unmute():
            if self.listen_thread and not (self.speak_thread and self.speak_thread.is_speaking):
                self.listen_thread.set_echo_mute(False)
        QTimer.singleShot(250, _safe_unmute)

    def handle_interrupt(self):
        """Immediately interrupts active speech synthesis and LLM streaming when Escape is pressed."""
        interrupted = False
        if self.brain_thread:
            self._active_brain_req_id = self.brain_thread.cancel_current() + 1
        if self.speak_thread and self.speak_thread.is_speaking:
            self.speak_thread.interrupt()
            interrupted = True
        if self.chat_view.streaming_widget is not None:
            self.chat_view.finish_ai_stream(self.chat_view._stream_buffer)
            interrupted = True
        self.chat_view.hide_thinking()
        if interrupted:
            self.chat_view.add_system_notice("Response interrupted (Escape)", "⏹️")
            self.header_bar.update_state(self.current_listen_state)
            self.visualizer.update_state(self.current_listen_state)

    # --- Chat & Prompt Processing (Non-Blocking via BrainThread) ---
    @pyqtSlot(str)
    def handle_suggestion_clicked(self, prompt: str):
        self.handle_user_prompt(prompt)

    @pyqtSlot(str)
    def handle_user_prompt(self, text: str):
        """
        Handle user input — renders the user message and dispatches to BrainThread.
        The brain processes the prompt in a background thread and emits signals
        for live tokens, sentences (TTS), and completion.
        """
        text = text.strip()
        if not text:
            return

        # 1. Reset any prior speech interrupt flag for this new turn
        if self.speak_thread:
            self.speak_thread.reset_interrupt()

        # 2. Render User Message
        self.chat_view.add_user_message(text)
        self.chat_view.show_thinking()
        self.header_bar.update_state("PROCESSING")

        # 3. Dispatch to Brain Thread (non-blocking!)
        self._active_brain_req_id = self.brain_thread.process(text)

    @pyqtSlot(int, str)
    def _on_brain_token(self, req_id: int, token: str):
        if req_id != self._active_brain_req_id:
            return
        self.chat_view.append_ai_stream_token(token)

    @pyqtSlot(int, str)
    def _on_brain_sentence(self, req_id: int, sentence: str):
        """
        Called for each complete sentence as the LLM generates it.
        Sends the sentence to TTS for pipelined speech synthesis —
        Dhatri starts speaking Sentence 1 while the LLM generates Sentence 2+.
        """
        if req_id != self._active_brain_req_id:
            return
        self.speak_thread.speak(sentence)

    @pyqtSlot(int, str)
    def _on_brain_response_complete(self, req_id: int, response: str):
        """
        Called when the full LLM response is complete.
        Finalizes the streamed message with rich markdown and code cards.
        """
        if req_id != self._active_brain_req_id:
            return
        self.chat_view.finish_ai_stream(response)
        self.header_bar.update_state(self.current_listen_state)

    @pyqtSlot(int)
    def _on_brain_cancelled(self, req_id: int):
        if req_id != self._active_brain_req_id:
            return
        self.chat_view.hide_thinking()
        self.header_bar.update_state(self.current_listen_state)

    @pyqtSlot(int, str)
    def _on_brain_error(self, req_id: int, error_msg: str):
        """Called when the Brain encounters an error during processing."""
        if req_id != 0 and req_id != self._active_brain_req_id:
            return
        self.chat_view.discard_ai_stream()
        self.chat_view.hide_thinking()
        self.chat_view.add_system_notice(f"Brain: {error_msg}", "⚠️")
        self.header_bar.update_state(self.current_listen_state)

    def handle_clear_chat(self):
        self.chat_view.clear_chat()
        # Stop any ongoing speech and brain inference
        if self.speak_thread:
            self.speak_thread.interrupt()
        # Also clear the Brain's conversation window so context resets
        if self.brain_thread:
            self._active_brain_req_id += 1
            self.brain_thread.clear_conversation()
        self.header_bar.update_state(self.current_listen_state)

    def show_diagnostics(self):
        diag = DiagnosticsDialog(self)
        diag.exec()

    def show_settings(self):
        diag = SettingsDialog(self)
        diag.settings_applied.connect(self._on_settings_applied)
        diag.exec()

    def show_face_enrollment(self):
        from gui.components.face_enrollment_dialog import FaceEnrollmentDialog
        from vision_microservice import main_vision_service as vms

        before = vms.list_enrolled_people() if vms._face_engine is not None else None
        before_sig = (
            [(p["name"], p["count"]) for p in before] if before is not None else None
        )
        dlg = FaceEnrollmentDialog(self)
        latest_counts = {"people": 0, "templates": 0, "changed": False}

        def _on_updated(people: int, templates: int):
            latest_counts["people"] = people
            latest_counts["templates"] = templates
            latest_counts["changed"] = True

        dlg.faces_updated.connect(_on_updated)
        dlg.exec()
        if latest_counts["changed"]:
            after = vms.list_enrolled_people()
            after_sig = [(p["name"], p["count"]) for p in after]
            if before_sig is None or after_sig != before_sig:
                p_cnt = latest_counts["people"]
                t_cnt = latest_counts["templates"]
                self.chat_view.add_system_notice(
                    f"Known Faces updated: {p_cnt} {'person' if p_cnt == 1 else 'people'} ({t_cnt} templates)",
                    "👤",
                )

    def _on_settings_applied(self, new_config):
        # Update active voice
        voice_path = new_config.get("voice", {}).get("default_voice")
        if voice_path and self.speak_thread:
            self.speak_thread.set_voice(voice_path)

        # Update auto-send UI toggle
        auto_send = new_config.get("general", {}).get("auto_send", True)
        self.input_bar.auto_send_btn.setChecked(auto_send)

        # If vision was active, restart only if camera index or YOLO model changed;
        # otherwise hot-reload frame_skip / confidence / similarity thresholds in place.
        if self.vision_panel and hasattr(self.vision_panel, "refresh_model_tag"):
            self.vision_panel.refresh_model_tag()
        if self.video_thread and self.video_thread.isRunning():
            v_cfg = new_config.get("vision", {})
            new_cam = v_cfg.get("camera_index", 0)
            new_model = v_cfg.get("yolo_model", "yoloe-26m-seg.pt")
            if new_cam != self._active_vision_cam or new_model != self._active_vision_model:
                self.stop_vision()
                self.start_vision()
            else:
                try:
                    from vision_microservice import main_vision_service as vms

                    vms.update_vision_config(
                        frame_skip=v_cfg.get("inference_frame_skip"),
                        yolo_conf_threshold=v_cfg.get("yolo_conf_threshold"),
                        yolo_imgsz=v_cfg.get("yolo_imgsz"),
                        open_vocab_classes=v_cfg.get("open_vocab_classes", []),
                        face_similarity_threshold=v_cfg.get("face_similarity_threshold"),
                    )
                except Exception:
                    pass

        # If listen was active and audio settings changed, restart listen thread
        if self.listen_thread and self.listen_thread.isRunning():
            self.stop_listen()
            self.start_listen()

        # Reload Brain settings live
        if self.brain_thread:
            self.brain_thread.reload_config()

        self.chat_view.add_system_notice("Preferences and hardware settings updated", "⚙️")

    def closeEvent(self, event):
        # If minimize to tray is enabled, hide window instead of terminating
        if not self._is_force_quitting and config.get("general", "minimize_to_tray", False):
            event.ignore()
            self.hide()
            if self.tray_icon:
                self.tray_icon.showMessage(
                    "Project Dhatri",
                    "Dhatri is running in the background. Click the tray icon to restore.",
                    QSystemTrayIcon.MessageIcon.Information,
                    2500
                )
            return

        self.stop_vision()
        self.stop_listen()
        if self.brain_thread:
            self.brain_thread.stop()
        if self.speak_thread:
            self.speak_thread.stop()
        if self.tray_icon:
            self.tray_icon.hide()
        event.accept()
