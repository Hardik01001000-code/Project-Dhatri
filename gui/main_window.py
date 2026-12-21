"""Main Desktop Orchestrator for Project Dhatri CyberLife FUI."""

from __future__ import annotations

import sys

from PyQt6.QtCore import QTimer, pyqtSlot
from PyQt6.QtGui import QAction, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QMainWindow,
    QMenu,
    QStackedWidget,
    QStyle,
    QSystemTrayIcon,
    QVBoxLayout,
)

from config_manager import config
from brain.router import redact_guard_command
from gui.components.core_hud_view import CoreHudView
from gui.components.diagnostics_dialog import DiagnosticsView
from gui.components.face_enrollment_dialog import FaceEnrollmentDialog, BiometricMatrixView
from gui.components.fui_widgets import FuiCanvasWidget
from gui.components.header_bar import HeaderBar
from gui.components.input_bar import InputBar
from gui.components.master_auth_dialog import OwnerPasswordDialog
from gui.components.settings_dialog import SettingsDialog
from gui.service_state import ServiceStateStore, ServiceStatus
from gui.styles import COLOR_PRIMARY, COLOR_SURFACE, COLOR_TEXT_PRIMARY, DARK_THEME_QSS
from gui.telemetry import get_cached_hardware_telemetry
from gui.threads.brain_thread import BrainThread
from gui.threads.listen_thread import ListenThread
from gui.threads.speak_thread import SpeakThread
from gui.threads.video_thread import VideoThread
from gui.vision_window import VisionWindow


class MainWindow(QMainWindow):
    """CyberLife FUI Desktop Interface for Project Dhatri.

    Orchestrates all 4 Stitch FUI views:
      - Screen 1: Hero Tactical Core (Chibi Dhatri + Memory + Subsystems + RTX Telemetry)
      - Screen 2: Multimodal Tactical HUD (Dialogue Stream + Chibi Subtitle Core + Live Optics)
      - Screen 3: Biocomponent Diagnostics Bay (Wireframe Schematic + Edge Mesh Telemetry)
      - Screen 4: Biometric Identity Matrix (SCRFD 5-Point Scanner + Identity Roster)
    """

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Project Dhatri — CyberLife Neural Interface")
        self.resize(1320, 860)
        self.setMinimumSize(980, 660)
        self._is_force_quitting = False

        self.setStyleSheet(DARK_THEME_QSS)

        # Central Obsidian Dot/Grid FUI Canvas
        self.central_widget = FuiCanvasWidget()
        self.central_widget.setObjectName("centralWidget")
        self.setCentralWidget(self.central_widget)

        root_layout = QVBoxLayout(self.central_widget)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # 1. Ultra-Slim 44px Transparent Header
        self.header_bar = HeaderBar()
        self.header_bar.set_offline_mode(bool(config.get("brain", "offline_mode", False)))
        self.header_bar.vision_toggled.connect(self.toggle_vision)
        self.header_bar.listen_toggled.connect(self.toggle_listen)
        self.header_bar.mute_toggled.connect(self.toggle_mute)
        self.header_bar.clear_chat_clicked.connect(self.handle_clear_chat)
        self.header_bar.diagnostics_clicked.connect(self._on_header_diagnostics_clicked)
        self.header_bar.settings_clicked.connect(self.show_settings)
        self.header_bar.lock_clicked.connect(self._on_lock_pill_clicked)
        self.header_bar.core_clicked.connect(self.show_core)
        root_layout.addWidget(self.header_bar)

        # 2. Multi-Screen FUI Stack (Core/Multimodal -> Diagnostics -> Biometric Matrix)
        self.workspace_stack = QStackedWidget()

        self.core_hud = CoreHudView()
        self.chat_view = self.core_hud.chat_view
        self.vision_panel = self.core_hud.vision_panel
        self.chat_view.suggestion_clicked.connect(self.handle_suggestion_clicked)
        self.core_hud.directive_triggered.connect(self.handle_user_prompt)
        self.core_hud.face_matrix_requested.connect(self.show_face_enrollment)
        self.core_hud.activate_vision_requested.connect(self._activate_vision_from_ui)
        self.vision_panel.detach_requested.connect(self.pop_out_vision)
        self.vision_panel.enroll_faces_requested.connect(self.show_face_enrollment)
        self.vision_panel.close_requested.connect(self._on_vision_panel_closed)

        self.diagnostics_view = DiagnosticsView(host_window=self)
        self.diagnostics_view.manage_faces_requested.connect(self.show_face_enrollment)
        self.diagnostics_view.close_requested.connect(self.show_core)

        self.biometric_view = BiometricMatrixView(auto_init=False)
        self.biometric_view.faces_updated.connect(self._on_faces_updated)

        self.workspace_stack.addWidget(self.core_hud)          # 0: Screen 1 & 2
        self.workspace_stack.addWidget(self.diagnostics_view)  # 1: Screen 3
        self.workspace_stack.addWidget(self.biometric_view)    # 2: Screen 4
        root_layout.addWidget(self.workspace_stack, stretch=1)

        # 3. Floating Smoked-Glass Capsule Command Dock
        self.input_bar = InputBar()
        self.input_bar.send_requested.connect(self.handle_user_prompt)
        self.input_bar.interrupt_requested.connect(self.handle_interrupt)
        self.input_bar.mic_toggle_requested.connect(lambda: self.header_bar.listen_btn.toggle())
        if not config.get("general", "auto_send", True):
            self.input_bar.auto_send_btn.setChecked(False)
        root_layout.addWidget(self.input_bar)

        # Removed hidden VisualizerOverlay (saved idle 60 FPS timer)
        self.visualizer = None

        # Unified Service Readiness State Store
        self.service_states = ServiceStateStore(self)
        self.service_states.state_changed.connect(self._on_service_state_changed)

        self._setup_shortcuts()
        self._setup_tray_icon()

        # Subsystem State
        self.vision_window = None
        self.video_thread = None
        self._active_vision_cam = config.get("vision", "camera_index", 0)
        self._active_vision_model = config.get("vision", "yolo_model", "yoloe-26m-seg.pt")
        self._vision_online_announced = False
        self.listen_thread = None
        self.current_listen_state = "LOADING"
        self._active_brain_req_id = 0
        self._brain_busy = False
        self._barge_in_enabled = bool(config.get("audio", "barge_in_enabled", False))
        self._follow_up_window_sec = max(
            0.0, float(config.get("audio", "follow_up_window_sec", 4.5))
        )
        self._pending_follow_up = False
        self._last_faces_sig: list[tuple[str, int]] | None = None

        self._echo_unmute_timer = QTimer(self)
        self._echo_unmute_timer.setSingleShot(True)
        self._echo_unmute_timer.setInterval(600)
        self._echo_unmute_timer.timeout.connect(self._safe_unmute)

        # Background Threads
        self.brain_thread = BrainThread()
        self.brain_thread.request_token.connect(self._on_brain_token)
        self.brain_thread.request_sentence.connect(self._on_brain_sentence)
        self.brain_thread.request_complete.connect(self._on_brain_response_complete)
        self.brain_thread.request_cancelled.connect(self._on_brain_cancelled)
        self.brain_thread.request_error.connect(self._on_brain_error)
        if hasattr(self.brain_thread, "password_required"):
            self.brain_thread.password_required.connect(self._on_password_required)
        if hasattr(self.brain_thread, "reminder_due"):
            self.brain_thread.reminder_due.connect(self._on_brain_reminder_due)
        if hasattr(self.brain_thread, "status_signal"):
            self.brain_thread.status_signal.connect(
                lambda st, det: self.service_states.set_state("brain", st, det)
            )
        self.brain_thread.start()

        self.speak_thread = SpeakThread()
        self.speak_thread.speaking_started.connect(self._on_speaking_started)
        self.speak_thread.speaking_finished.connect(self._on_speaking_finished)
        self.speak_thread.speaking_rms.connect(self._on_speaking_rms)
        if hasattr(self.speak_thread, "status_signal"):
            self.speak_thread.status_signal.connect(
                lambda st, det: self.service_states.set_state("speak", st, det)
            )
        if self.speak_thread.is_muted:
            self.header_bar.set_mute_checked(True)
            self.service_states.set_state("speak", ServiceStatus.MUTED_LAZY, "Voice muted (deferred load)")
        self.speak_thread.start()

        self.start_listen()
        self._apply_all_service_states()

        # Live Telemetry Poller (1.5s)
        self._telemetry_timer = QTimer(self)
        self._telemetry_timer.setInterval(1500)
        self._telemetry_timer.timeout.connect(self._refresh_live_telemetry)
        self._telemetry_timer.start()
        self._initial_telemetry_timer = QTimer(self)
        self._initial_telemetry_timer.setSingleShot(True)
        self._initial_telemetry_timer.setInterval(250)
        self._initial_telemetry_timer.timeout.connect(self._refresh_live_telemetry)
        self._initial_telemetry_timer.start()

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence("Ctrl+Shift+V"), self, activated=lambda: self.header_bar.vision_btn.toggle())
        QShortcut(QKeySequence("Ctrl+Space"), self, activated=lambda: self.header_bar.listen_btn.toggle())
        QShortcut(QKeySequence("Ctrl+Shift+Space"), self, activated=self.trigger_push_to_talk)
        QShortcut(QKeySequence("Ctrl+M"), self, activated=lambda: self.header_bar.mute_btn.toggle())
        QShortcut(QKeySequence("Ctrl+L"), self, activated=self.handle_clear_chat)
        QShortcut(QKeySequence("Ctrl+,"), self, activated=self.show_settings)
        QShortcut(QKeySequence("Escape"), self, activated=self._handle_escape_shortcut)
        QShortcut(QKeySequence("F1"), self, activated=self.show_diagnostics)
        QShortcut(QKeySequence("Ctrl+I"), self, activated=self.show_diagnostics)

    def _handle_escape_shortcut(self) -> None:
        if self._is_ai_busy():
            self.handle_interrupt()
            return
        if self.workspace_stack.currentIndex() != 0:
            self.show_core()
        else:
            self.handle_interrupt()

    def _setup_tray_icon(self) -> None:
        if not QSystemTrayIcon.isSystemTrayAvailable():
            self.tray_icon = None
            return

        self.tray_icon = QSystemTrayIcon(self)
        tray_menu = QMenu()
        tray_menu.setStyleSheet(
            f"QMenu {{ background-color: {COLOR_SURFACE}; color: {COLOR_TEXT_PRIMARY}; "
            f"border: 1px solid rgba(56, 189, 248, 0.25); border-radius: 2px; padding: 6px; }}"
            f"QMenu::item {{ padding: 6px 20px; }}"
            f"QMenu::item:selected {{ background-color: rgba(56, 189, 248, 0.22); color: {COLOR_PRIMARY}; }}"
        )

        show_action = QAction("Open Dhatri", self)
        show_action.triggered.connect(self._restore_from_tray)
        tray_menu.addAction(show_action)

        mute_action = QAction("Toggle Voice Mute", self)
        mute_action.triggered.connect(lambda: self.header_bar.mute_btn.toggle())
        tray_menu.addAction(mute_action)

        settings_action = QAction("Settings...", self)
        settings_action.triggered.connect(self.show_settings)
        tray_menu.addAction(settings_action)

        faces_action = QAction("Biometric Faces...", self)
        faces_action.triggered.connect(self.show_face_enrollment)
        tray_menu.addAction(faces_action)

        diag_action = QAction("Biocomponent Diagnostics...", self)
        diag_action.triggered.connect(self.show_diagnostics)
        tray_menu.addAction(diag_action)

        tray_menu.addSeparator()

        quit_action = QAction("Exit Dhatri", self)
        quit_action.triggered.connect(self._force_quit)
        tray_menu.addAction(quit_action)

        self.tray_icon.setContextMenu(tray_menu)
        self.tray_icon.activated.connect(self._on_tray_activated)

        app_icon = self.windowIcon()
        if app_icon.isNull():
            app_icon = self.style().standardIcon(QStyle.StandardPixmap.SP_ComputerIcon)
        self.tray_icon.setIcon(app_icon)
        self.tray_icon.setToolTip("Project Dhatri — CyberLife Neural Interface")
        self.tray_icon.show()

    def _on_tray_activated(self, reason) -> None:
        if reason in (QSystemTrayIcon.ActivationReason.Trigger, QSystemTrayIcon.ActivationReason.DoubleClick):
            self._restore_from_tray()

    def _restore_from_tray(self) -> None:
        self.showNormal()
        self.activateWindow()
        self.raise_()

    def _force_quit(self) -> None:
        self._is_force_quitting = True
        self.close()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.visualizer:
            self.visualizer.setGeometry(self.chat_view.rect())

    def _sync_workspace_mode(self) -> None:
        vision_on = bool(self.header_bar.vision_btn.isChecked())
        multimodal = self.core_hud.sync_mode(self.chat_view.has_messages, vision_on)
        idx = self.workspace_stack.currentIndex()
        page_key = "core" if idx == 0 else ("diagnostics" if idx == 1 else "faces")
        self.header_bar.set_page_context(page_key, multimodal_active=multimodal)

    def _apply_all_service_states(self) -> None:
        snap = self.service_states.snapshot()
        for sid, info in snap.items():
            self.header_bar.set_service_state(sid, info.status, info.detail)
        self.core_hud.apply_service_states(snap)
        self.input_bar.set_brain_service_status(snap["brain"].status, snap["brain"].detail)
        self.input_bar.set_listen_service_status(snap["listen"].status, snap["listen"].detail)

    @pyqtSlot(str, str, str)
    def _on_service_state_changed(self, service_id: str, status_val: str, detail: str) -> None:
        self.header_bar.set_service_state(service_id, status_val, detail)
        self.core_hud.apply_service_states(self.service_states.snapshot())
        if service_id == "brain":
            self.input_bar.set_brain_service_status(status_val, detail)
        elif service_id == "listen":
            self.input_bar.set_listen_service_status(status_val, detail)
        elif service_id == "vision" and status_val == "online" and not self._vision_online_announced:
            self._vision_online_announced = True
            self.chat_view.add_system_notice("Optic stream online (live detections active)", "◈")
        if self.workspace_stack.currentIndex() == 1:
            self.diagnostics_view.refresh_diagnostics()

    def _refresh_live_telemetry(self) -> None:
        b_diag = {}
        if getattr(self, "brain_thread", None) and hasattr(self.brain_thread, "get_diagnostics"):
            try:
                b_diag = self.brain_thread.get_diagnostics() or {}
            except Exception:
                b_diag = {}
        self.header_bar.update_identity_status(b_diag.get("master_guard") or {})

        idx = self.workspace_stack.currentIndex()
        if idx == 2:
            return
        if idx == 1:
            self.diagnostics_view.refresh_diagnostics()
            return

        hw = get_cached_hardware_telemetry()
        s_diag = {}
        if getattr(self, "speak_thread", None) and hasattr(self.speak_thread, "get_diagnostics"):
            try:
                s_diag = self.speak_thread.get_diagnostics() or {}
            except Exception:
                s_diag = {}

        l_diag = getattr(self.listen_thread, "latest_diagnostics", {}) or {} if self.listen_thread else {}

        v_diag = {}
        v_broadcast = {}
        vms = sys.modules.get("vision_microservice.main_vision_service")
        if vms is not None:
            try:
                v_diag = vms.get_vision_diagnostics() or {}
                v_broadcast = vms.get_latest_broadcast_data() or {}
            except Exception:
                pass

        self.core_hud.update_telemetry(
            hw=hw,
            brain_diag=b_diag,
            listen_diag=l_diag,
            speak_diag=s_diag,
            vision_diag=v_diag,
            vision_broadcast=v_broadcast,
            listen_state=self.current_listen_state,
            ai_busy=self._is_ai_busy(),
            service_states=self.service_states.snapshot(),
        )

    # --- Page Navigation (Core / Diagnostics / Biometric Matrix) ---
    def show_core(self) -> None:
        if self.workspace_stack.currentIndex() == 2:
            self.biometric_view.stop_preview()
        self.workspace_stack.setCurrentIndex(0)
        self.input_bar.show()
        self._sync_workspace_mode()
        self._refresh_live_telemetry()

    def _on_header_diagnostics_clicked(self) -> None:
        if self.workspace_stack.currentIndex() == 1:
            self.show_core()
        else:
            self.show_diagnostics()

    def show_diagnostics(self) -> None:
        if self.workspace_stack.currentIndex() == 2:
            self.biometric_view.stop_preview()
        self.workspace_stack.setCurrentIndex(1)
        self.input_bar.hide()
        self._sync_workspace_mode()
        self.diagnostics_view.refresh_diagnostics()

    def show_face_enrollment(self) -> None:
        vms = sys.modules.get("vision_microservice.main_vision_service")
        if vms is not None and getattr(vms, "_face_engine", None) is not None:
            try:
                before = vms.list_enrolled_people()
                self._last_faces_sig = [(p["name"], p["count"]) for p in before]
            except Exception:
                self._last_faces_sig = None
        else:
            self._last_faces_sig = None

        self.workspace_stack.setCurrentIndex(2)
        self.input_bar.hide()
        self.biometric_view.refresh_all_data()
        if vms is not None and vms.is_vision_active():
            self.biometric_view.start_preview()
        self._sync_workspace_mode()

    @pyqtSlot(int, int)
    def _on_faces_updated(self, people_cnt: int, templates_cnt: int) -> None:
        try:
            from vision_microservice import main_vision_service as vms

            after = vms.list_enrolled_people()
            after_sig = [(p["name"], p["count"]) for p in after]
            if self._last_faces_sig is not None and after_sig != self._last_faces_sig:
                self._last_faces_sig = after_sig
                self.chat_view.add_system_notice(
                    f"Biometric profiles updated: {people_cnt} "
                    f"{'subject' if people_cnt == 1 else 'subjects'} ({templates_cnt} embeddings)",
                    "◈",
                )
        except Exception:
            pass

    # --- Vision Microservice Controls ---
    def _activate_vision_from_ui(self) -> None:
        if not self.header_bar.vision_btn.isChecked():
            self.header_bar.vision_btn.setChecked(True)

    def _on_vision_panel_closed(self) -> None:
        self.header_bar.set_vision_checked(False)
        self.stop_vision()

    def toggle_vision(self, checked: bool) -> None:
        if checked:
            self.start_vision()
        else:
            self.stop_vision()

    def start_vision(self) -> None:
        self._active_vision_cam = config.get("vision", "camera_index", 0)
        self._active_vision_backend = config.get("vision", "camera_backend", "auto")
        self._active_vision_model = config.get("vision", "yolo_model", "yoloe-26m-seg.pt")
        self._vision_online_announced = False
        self.service_states.set_state("vision", ServiceStatus.LOADING, "Starting camera & models...")
        if self.vision_panel and hasattr(self.vision_panel, "refresh_model_tag"):
            self.vision_panel.refresh_model_tag()
            self.vision_panel.apply_display_options()
            self.vision_panel.set_status_state("LOADING", "Starting camera & models...")
        if not self.video_thread or not self.video_thread.isRunning():
            self.video_thread = VideoThread()
            self.video_thread.frame_ready.connect(self._on_video_frame_ready)
            self.video_thread.status_signal.connect(self._on_vision_status)
            self.video_thread.error_signal.connect(self._on_vision_error)
            self.video_thread.start()

        if self.vision_window and self.vision_window.isVisible():
            self.vision_window.show()
        self._sync_workspace_mode()

        mode_label = (
            "YOLOE-26 Open-Vocab + ArcFace"
            if "yoloe" in str(self._active_vision_model).lower()
            else "YOLO26 + ArcFace"
        )
        self.chat_view.add_system_notice(f"Initializing optic stream ({mode_label})...", "◐")

    @pyqtSlot(str, str)
    def _on_vision_status(self, state: str, message: str) -> None:
        self.vision_panel.set_status_state(state, message)
        self.service_states.set_state("vision", state, message)

    @pyqtSlot(str)
    def _on_vision_error(self, message: str) -> None:
        self.service_states.set_state("vision", ServiceStatus.ERROR, message)
        self.chat_view.add_system_notice(f"Vision: {message}", "!")

    @pyqtSlot()
    def _on_video_frame_ready(self) -> None:
        if not self.video_thread or self.vision_window is not None:
            return
        pkt = self.video_thread.consume_latest_packet()
        if pkt is not None:
            self.vision_panel.update_frame_packet(pkt)

    def stop_vision(self) -> None:
        self._vision_online_announced = False
        if self.vision_panel:
            self.vision_panel.set_offline_state()
        self.service_states.set_state("vision", ServiceStatus.OFFLINE, "Optic pipeline stopped.")

        if self.vision_window:
            self.vision_window.close()
            self.vision_window = None

        if self.video_thread:
            try:
                self.video_thread.frame_ready.disconnect()
                self.video_thread.change_pixmap_signal.disconnect()
                self.video_thread.status_signal.disconnect()
                self.video_thread.error_signal.disconnect()
            except Exception:
                pass
            if self.video_thread.isRunning():
                self.video_thread.stop()
            self.video_thread = None

        self._sync_workspace_mode()

    def pop_out_vision(self) -> None:
        if self.video_thread:
            try:
                self.video_thread.frame_ready.disconnect(self._on_video_frame_ready)
            except Exception:
                pass
        if self.vision_panel and hasattr(self.vision_panel, "set_detached_state"):
            self.vision_panel.set_detached_state(True)
        if not self.vision_window:
            self.vision_window = VisionWindow(thread=self.video_thread)
            self.vision_window.window_closed.connect(self._on_vision_window_closed)
        self.vision_window.show()

    def _on_vision_window_closed(self) -> None:
        self.vision_window = None
        if self.vision_panel and hasattr(self.vision_panel, "set_detached_state"):
            self.vision_panel.set_detached_state(False)
        if self.header_bar.vision_btn.isChecked() and self.video_thread:
            try:
                self.video_thread.frame_ready.disconnect(self._on_video_frame_ready)
            except Exception:
                pass
            self.video_thread.frame_ready.connect(self._on_video_frame_ready)

    # --- Listening Microservice Controls ---
    def toggle_listen(self, checked: bool) -> None:
        if checked:
            self.start_listen()
            self.chat_view.add_system_notice("Microphone armed for wake word 'Dhatri'", "◈")
        else:
            self.stop_listen()
            self.chat_view.add_system_notice("Microphone listening paused", "◌")

    def start_listen(self) -> None:
        self._barge_in_enabled = bool(config.get("audio", "barge_in_enabled", False))
        self._follow_up_window_sec = max(
            0.0, float(config.get("audio", "follow_up_window_sec", 4.5))
        )
        self.current_listen_state = "LOADING"
        self.service_states.set_state("listen", ServiceStatus.LOADING, "Starting microphone & wake word...")
        self.listen_thread = ListenThread()
        self.listen_thread.state_signal.connect(self.handle_listen_state)
        self.listen_thread.rms_signal.connect(self.handle_listen_rms)
        self.listen_thread.text_signal.connect(self.handle_transcription)
        self.listen_thread.error_signal.connect(self._on_listen_error)
        self.listen_thread.warn_signal.connect(self._on_listen_warn)
        self.listen_thread.missed_signal.connect(self._on_listen_missed)
        if hasattr(self.listen_thread, "status_signal"):
            self.listen_thread.status_signal.connect(
                lambda st, det: self.service_states.set_state("listen", st, det)
            )
        self.listen_thread.start()
        self._sync_echo_mute()

    def trigger_push_to_talk(self) -> None:
        """Immediately arm speech capture via Ctrl+Shift+Space without wake word."""
        if not self.listen_thread or not self.listen_thread.isRunning():
            self.header_bar.listen_btn.setChecked(True)
            return
        if self._is_ai_busy():
            self.handle_interrupt()
        if hasattr(self.listen_thread, "trigger_listen"):
            self.listen_thread.trigger_listen()
        self.chat_view.add_system_notice("Push-to-Talk active — speak now...", "◉")

    def stop_listen(self) -> None:
        self._echo_unmute_timer.stop()
        self._pending_follow_up = False
        self.current_listen_state = "STANDBY"
        self.service_states.set_state("listen", ServiceStatus.OFFLINE, "Microphone paused.")
        self.header_bar.set_echo_gated(False)
        self.header_bar.update_state("STANDBY")
        self.input_bar.update_audio_state("STANDBY")
        self.core_hud.update_ai_state("STANDBY")
        if self.listen_thread and self.listen_thread.isRunning():
            self.listen_thread.stop()
            self.listen_thread = None

    @pyqtSlot(str)
    def handle_listen_state(self, state: str) -> None:
        self.current_listen_state = state
        self.input_bar.update_audio_state(state)
        upper_state = state.upper()

        if upper_state == "RECORDING":
            if not self._barge_in_enabled and self._is_ai_busy():
                self._sync_echo_mute()
                return

            if self._barge_in_enabled:
                if self.speak_thread:
                    was_speaking = self.speak_thread.is_speaking
                    self.speak_thread.interrupt()
                    if was_speaking:
                        self.chat_view.add_system_notice("Wake word detected! Speech stopped.", "■")
                if self.brain_thread and self._brain_busy:
                    self._active_brain_req_id = self.brain_thread.cancel_current() + 1
                    self._brain_busy = False
                    if self.chat_view.streaming_widget is not None:
                        self.chat_view.finish_ai_stream(self.chat_view._stream_buffer)
                    else:
                        self.chat_view.hide_thinking()

            self.header_bar.update_state(state)
            self.core_hud.update_ai_state(state)
            self.input_bar.set_ai_busy(self._is_ai_busy())
            self.chat_view.add_system_notice("Wake word recognized — capturing speech...", "◉")
            return

        if upper_state == "FOLLOW_UP":
            self.header_bar.update_state("WAKEWORD")
            self.core_hud.update_ai_state("WAKEWORD", "Listening for follow-up...")
            self.chat_view.add_system_notice(
                "Listening for a follow-up — speak anytime...", "◎"
            )
            return

        if upper_state == "STT_LOADING":
            self.service_states.set_state("listen", ServiceStatus.LOADING, "Warming up speech recognition model...")
            self.header_bar.update_state("STT_LOADING")
            self.core_hud.update_ai_state("STT_LOADING", "Warming up speech engine...")
            self.chat_view.show_thinking()
            self.chat_view.add_system_notice(
                "Warming up speech engine — transcribing shortly...", "◈"
            )
            return

        if upper_state == "PROCESSING":
            self.header_bar.update_state(state)
            self.core_hud.update_ai_state(state)
            self.chat_view.show_thinking()
        elif upper_state in ("WAKEWORD", "STANDBY", "RECOVERING", "MIC_ERROR"):
            if not self._is_ai_busy():
                self.header_bar.update_state(state)
                self.core_hud.update_ai_state(state)
                self.chat_view.hide_thinking()
        else:
            self.header_bar.update_state(state)
            self.core_hud.update_ai_state(state)

    @pyqtSlot(str)
    def _on_listen_error(self, message: str) -> None:
        self.chat_view.hide_thinking()
        self.chat_view.add_system_notice(f"Microphone: {message}", "!")
        self.core_hud.update_ai_state("MIC_ERROR", message)

    @pyqtSlot(str)
    def _on_listen_warn(self, message: str) -> None:
        self.chat_view.add_system_notice(message, "◈")

    @pyqtSlot()
    def _on_listen_missed(self) -> None:
        self.chat_view.add_system_notice("Didn't catch that — try speaking again.", "◌")

    @pyqtSlot(float)
    def handle_listen_rms(self, rms: float) -> None:
        self.header_bar.update_rms(rms)
        self.core_hud.update_rms(rms)

    @pyqtSlot(str)
    def handle_transcription(self, text: str) -> None:
        self.chat_view.hide_thinking()
        text = text.strip()
        if not text:
            return

        if self.input_bar.is_auto_send_enabled():
            self._pending_follow_up = self._follow_up_window_sec > 0.0
            self.handle_user_prompt(text, source="listen")
        else:
            self.input_bar.set_input_text(text)

    # --- Speech Synthesis & Acoustic Echo Mitigation ---
    def _is_speak_active(self) -> bool:
        if not self.speak_thread or self.speak_thread.is_muted:
            return False
        if hasattr(self.speak_thread, "is_active"):
            return bool(self.speak_thread.is_active())
        if self.speak_thread.is_speaking:
            return True
        player = getattr(self.speak_thread, "player", None)
        if player is not None and getattr(player, "is_busy", False):
            return True
        tq = getattr(self.speak_thread, "text_queue", None)
        return bool(tq is not None and not tq.empty())

    def _is_ai_busy(self) -> bool:
        return self._brain_busy or self._is_speak_active()

    def _should_echo_mute_mic(self) -> bool:
        if self._is_speak_active():
            return True
        if self._barge_in_enabled:
            return False
        tts_unmuted = self.speak_thread is not None and not self.speak_thread.is_muted
        return self._brain_busy and tts_unmuted

    def _sync_echo_mute(self) -> None:
        if not self.listen_thread:
            self._echo_unmute_timer.stop()
            self.header_bar.set_echo_gated(False)
            return
        if self._should_echo_mute_mic():
            self._echo_unmute_timer.stop()
            self.listen_thread.set_echo_mute(True)
            self.header_bar.set_echo_gated(True)
        elif self.listen_thread.mute_event.is_set() and not self._echo_unmute_timer.isActive():
            self._echo_unmute_timer.start()

    def _safe_unmute(self) -> None:
        if self.listen_thread and not self._should_echo_mute_mic():
            self.listen_thread.set_echo_mute(False)
            self.header_bar.set_echo_gated(False)
            if self._pending_follow_up and self._follow_up_window_sec > 0.0:
                self._pending_follow_up = False
                if hasattr(self.listen_thread, "trigger_follow_up"):
                    self.listen_thread.trigger_follow_up()

    def toggle_mute(self, checked: bool) -> None:
        self.speak_thread.set_muted(checked)
        self._sync_echo_mute()
        self.chat_view.add_system_notice(
            "Voice synthesis muted" if checked else "Voice synthesis enabled",
            "◌" if checked else "◈",
        )

    @pyqtSlot()
    def _on_speaking_started(self) -> None:
        self.header_bar.update_state("SPEAKING")
        self.input_bar.update_audio_state("SPEAKING")
        self.input_bar.set_ai_busy(True)
        self.core_hud.update_ai_state("SPEAKING")
        self._sync_echo_mute()

    @pyqtSlot(float)
    def _on_speaking_rms(self, rms: float) -> None:
        if self.speak_thread and self.speak_thread.is_speaking:
            self.header_bar.update_rms(rms)
            self.core_hud.update_rms(rms)

    @pyqtSlot()
    def _on_speaking_finished(self) -> None:
        if self._brain_busy:
            self.header_bar.update_state("PROCESSING")
            self.input_bar.update_audio_state("PROCESSING")
            self.core_hud.update_ai_state("PROCESSING")
        elif not self._is_speak_active():
            self.header_bar.update_state(self.current_listen_state)
            self.input_bar.update_audio_state(self.current_listen_state)
            self.input_bar.set_ai_busy(False)
            self.core_hud.update_ai_state(self.current_listen_state)

        if self.listen_thread and not self._should_echo_mute_mic():
            self._echo_unmute_timer.start()

    def handle_interrupt(self) -> None:
        interrupted = False
        self._brain_busy = False
        self._pending_follow_up = False
        if self.brain_thread:
            self._active_brain_req_id = self.brain_thread.cancel_current() + 1
        if self.speak_thread:
            if self._is_speak_active():
                interrupted = True
            self.speak_thread.interrupt()
        if self.chat_view.streaming_widget is not None:
            self.chat_view.finish_ai_stream(self.chat_view._stream_buffer)
            interrupted = True
        self.chat_view.hide_thinking()
        self.input_bar.set_ai_busy(False)
        self._sync_echo_mute()
        if interrupted:
            self.chat_view.add_system_notice("Response interrupted (Escape)", "■")
            self.header_bar.update_state(self.current_listen_state)
            self.input_bar.update_audio_state(self.current_listen_state)
            self.core_hud.update_ai_state(self.current_listen_state)

    # --- Chat & Prompt Processing (Non-Blocking via BrainThread) ---
    @pyqtSlot(str)
    def handle_suggestion_clicked(self, prompt: str) -> None:
        self.handle_user_prompt(prompt)

    @pyqtSlot(str)
    def handle_user_prompt(self, text: str, source: str = "text") -> None:
        text = text.strip()
        if not text:
            return

        if self.workspace_stack.currentIndex() != 0:
            self.show_core()

        if self.speak_thread:
            self.speak_thread.reset_interrupt()
        self._brain_busy = True
        self._sync_echo_mute()

        display_text = redact_guard_command(text)
        if (
            display_text == text
            and source == "text"
            and not text.startswith("/")
            and self.brain_thread
            and hasattr(self.brain_thread, "has_pending_password_challenge")
            and self.brain_thread.has_pending_password_challenge()
        ):
            display_text = "••••••••"

        self.chat_view.add_user_message(display_text)
        self.chat_view.show_thinking()
        self._sync_workspace_mode()

        self.header_bar.update_state("PROCESSING")
        self.input_bar.update_audio_state("PROCESSING")
        self.input_bar.set_ai_busy(True)
        self.core_hud.update_ai_state("PROCESSING")
        self.core_hud.set_live_subtitle("Synthesizing response locally...")

        try:
            self._active_brain_req_id = self.brain_thread.process(text, source=source)
        except TypeError:
            self._active_brain_req_id = self.brain_thread.process(text)

    @pyqtSlot(int, dict)
    def _on_password_required(self, _req_id: int, meta: dict) -> None:
        if not self.brain_thread:
            return
        others = bool(meta.get("others_present", False))
        reason = str(meta.get("reason") or "Verification required")
        self._prompt_owner_password_dialog(reason=reason, others_present=others)

    def _on_lock_pill_clicked(self) -> None:
        if not self.brain_thread:
            return
        status = self.brain_thread.get_identity_status()
        state = str(status.get("presence_state") or "")
        if status.get("is_master_authorized") and state != "master_alone" and state != "guard_disabled":
            self.brain_thread.lock_master()
            self.chat_view.add_system_notice("Locked — confidential info is protected.", "◈")
            self._refresh_live_telemetry()
            return
        if state == "master_alone":
            self.chat_view.add_system_notice("Master verified alone on camera.", "◈")
            return
        self._prompt_owner_password_dialog(
            reason=str(status.get("active_label") or "Enter owner password to unlock."),
            others_present=bool(status.get("others_present", False)),
        )

    def _prompt_owner_password_dialog(self, *, reason: str, others_present: bool) -> None:
        dlg = OwnerPasswordDialog(
            self,
            reason=reason,
            others_present=others_present,
            room_override_ttl_sec=int(config.get("brain", "master_room_override_ttl_seconds", 120)),
            unlock_ttl_sec=int(config.get("brain", "master_unlock_ttl_seconds", 300)),
        )
        if dlg.exec():
            pw, keep_unlocked = dlg.get_result()
            if pw and self.brain_thread:
                self._brain_busy = True
                self.chat_view.add_system_notice("Owner password submitted (masked).", "◈")
                self.chat_view.show_thinking()
                self._active_brain_req_id = self.brain_thread.unlock_and_replay(
                    pw,
                    allow_others=others_present,
                    keep_unlocked=keep_unlocked,
                )
        elif self.brain_thread:
            self.brain_thread.cancel_password_challenge()
        self._refresh_live_telemetry()

    @pyqtSlot(int, str)
    def _on_brain_token(self, req_id: int, token: str) -> None:
        if req_id != self._active_brain_req_id:
            return
        self.chat_view.append_ai_stream_token(token)
        if not self._is_speak_active() and self.chat_view._stream_buffer:
            self.core_hud.set_live_subtitle(self.chat_view._stream_buffer)

    @pyqtSlot(int, str)
    def _on_brain_sentence(self, req_id: int, sentence: str) -> None:
        if req_id != self._active_brain_req_id:
            return
        if self.listen_thread and self.speak_thread and not self.speak_thread.is_muted:
            self._echo_unmute_timer.stop()
            self.listen_thread.set_echo_mute(True)
            self.header_bar.set_echo_gated(True)
        self.core_hud.set_live_subtitle(sentence)
        self.speak_thread.speak(sentence)
        self._sync_echo_mute()

    @pyqtSlot(int, str)
    def _on_brain_response_complete(self, req_id: int, response: str) -> None:
        if req_id != self._active_brain_req_id:
            return
        self._brain_busy = False
        self.chat_view.finish_ai_stream(response)
        self.core_hud.set_live_subtitle(response)
        self.diagnostics_view.record_brain_activity(0.85)
        if not self._is_speak_active():
            self.header_bar.update_state(self.current_listen_state)
            self.input_bar.update_audio_state(self.current_listen_state)
            self.input_bar.set_ai_busy(False)
            self.core_hud.update_ai_state(self.current_listen_state)
            if (
                self._pending_follow_up
                and self._follow_up_window_sec > 0.0
                and self.listen_thread
                and not self.listen_thread.mute_event.is_set()
                and not self._echo_unmute_timer.isActive()
            ):
                self._echo_unmute_timer.start()
        self._sync_echo_mute()

    @pyqtSlot(int)
    def _on_brain_cancelled(self, req_id: int) -> None:
        if req_id != self._active_brain_req_id:
            return
        self._brain_busy = False
        self.chat_view.hide_thinking()
        if not self._is_speak_active():
            self.header_bar.update_state(self.current_listen_state)
            self.input_bar.update_audio_state(self.current_listen_state)
            self.input_bar.set_ai_busy(False)
            self.core_hud.update_ai_state(self.current_listen_state)
            if (
                self._pending_follow_up
                and self._follow_up_window_sec > 0.0
                and self.listen_thread
                and not self.listen_thread.mute_event.is_set()
                and not self._echo_unmute_timer.isActive()
            ):
                self._echo_unmute_timer.start()
        self._sync_echo_mute()

    @pyqtSlot(int, str)
    def _on_brain_error(self, req_id: int, error_msg: str) -> None:
        if req_id != 0 and req_id != self._active_brain_req_id:
            return
        self._brain_busy = False
        self._pending_follow_up = False
        self.chat_view.discard_ai_stream()
        self.chat_view.hide_thinking()
        self.chat_view.add_system_notice(f"Brain: {error_msg}", "!")
        self.core_hud.set_live_subtitle(error_msg)
        if not self._is_speak_active():
            self.header_bar.update_state("ERROR")
            self.input_bar.update_audio_state(self.current_listen_state)
            self.input_bar.set_ai_busy(False)
            self.core_hud.update_ai_state("ERROR", error_msg)
        self._sync_echo_mute()

    @pyqtSlot(str)
    def _on_brain_reminder_due(self, announcement: str) -> None:
        msg = (announcement or "").strip()
        if not msg:
            return
        self.chat_view.add_system_notice(msg, "⏰")
        self.core_hud.set_live_subtitle(msg)
        if self.speak_thread and not self.speak_thread.is_muted:
            if self.listen_thread:
                self._echo_unmute_timer.stop()
                self.listen_thread.set_echo_mute(True)
                self.header_bar.set_echo_gated(True)
            self.speak_thread.speak(msg)
            self._sync_echo_mute()

    def handle_clear_chat(self) -> None:
        self.chat_view.clear_chat()
        self._brain_busy = False
        self._pending_follow_up = False
        if self.speak_thread:
            self.speak_thread.interrupt()
        if self.brain_thread:
            self._active_brain_req_id += 1
            self.brain_thread.clear_conversation()
        self.input_bar.set_ai_busy(False)
        self._sync_echo_mute()
        self.header_bar.update_state(self.current_listen_state)
        self.core_hud.update_ai_state(self.current_listen_state)
        self._sync_workspace_mode()

    def show_settings(self) -> None:
        diag = SettingsDialog(self)
        diag.settings_applied.connect(self._on_settings_applied)
        diag.exec()

    def _on_settings_applied(self, new_config) -> None:
        voice_path = new_config.get("voice", {}).get("default_voice")
        if self.speak_thread:
            if voice_path:
                self.speak_thread.set_voice(voice_path)
            self.speak_thread.reload_config()

        auto_send = new_config.get("general", {}).get("auto_send", True)
        self.input_bar.auto_send_btn.setChecked(auto_send)

        self.header_bar.set_offline_mode(bool(new_config.get("brain", {}).get("offline_mode", False)))

        if self.vision_panel and hasattr(self.vision_panel, "refresh_model_tag"):
            self.vision_panel.refresh_model_tag()
            self.vision_panel.apply_display_options()
        if self.vision_window and hasattr(self.vision_window, "apply_display_options"):
            self.vision_window.apply_display_options()
        if self.video_thread and self.video_thread.isRunning():
            v_cfg = new_config.get("vision", {})
            self.video_thread.set_display_enhance(v_cfg.get("display_enhance", "none"))
            new_cam = v_cfg.get("camera_index", 0)
            new_backend = v_cfg.get("camera_backend", "auto")
            new_model = v_cfg.get("yolo_model", "yoloe-26m-seg.pt")
            if (
                new_cam != self._active_vision_cam
                or new_backend != getattr(self, "_active_vision_backend", "auto")
                or new_model != self._active_vision_model
            ):
                self.stop_vision()
                self.start_vision()
            else:
                try:
                    from vision_microservice import main_vision_service as vms

                    vms.update_vision_config(
                        frame_skip=v_cfg.get("inference_frame_skip"),
                        adaptive_frame_skip=v_cfg.get("adaptive_frame_skip"),
                        yolo_conf_threshold=v_cfg.get("yolo_conf_threshold"),
                        yolo_imgsz=v_cfg.get("yolo_imgsz"),
                        open_vocab_classes=v_cfg.get("open_vocab_classes", []),
                        face_similarity_threshold=v_cfg.get("face_similarity_threshold"),
                        camera_backend=new_backend,
                        mirror_feed=v_cfg.get("mirror_feed"),
                        fit_mode=v_cfg.get("fit_mode"),
                        display_enhance=v_cfg.get("display_enhance"),
                        overlay_style=v_cfg.get("overlay_style"),
                        face_model=v_cfg.get("face_model"),
                        secondary_face_model=v_cfg.get("secondary_face_model"),
                        face_det_model=v_cfg.get("face_det_model"),
                        face_execution_provider=v_cfg.get("face_execution_provider"),
                        face_enable_liveness=v_cfg.get("face_enable_liveness"),
                    )
                    if any(
                        k in v_cfg
                        for k in (
                            "face_model",
                            "secondary_face_model",
                            "face_det_model",
                            "face_execution_provider",
                        )
                    ):
                        fe = getattr(vms, "_face_engine", None)
                        if fe is not None and (
                            fe.requested_face_model != str(v_cfg.get("face_model", "auto"))
                            or str(fe.requested_secondary_model or "none")
                            != str(v_cfg.get("secondary_face_model", "auto"))
                            or fe.requested_det_model != str(v_cfg.get("face_det_model", "det_10g.onnx"))
                            or fe.execution_provider != str(v_cfg.get("face_execution_provider", "auto"))
                        ):
                            vms.load_models(force_reload_face=True)
                except Exception:
                    pass

        self._barge_in_enabled = bool(
            new_config.get("audio", {}).get(
                "barge_in_enabled", config.get("audio", "barge_in_enabled", False)
            )
        )
        self._follow_up_window_sec = max(
            0.0,
            float(
                new_config.get("audio", {}).get(
                    "follow_up_window_sec",
                    config.get("audio", "follow_up_window_sec", 4.5),
                )
            ),
        )
        if self.listen_thread and self.listen_thread.isRunning():
            self.stop_listen()
            self.start_listen()

        if self.brain_thread:
            self.brain_thread.reload_config()

        self.chat_view.add_system_notice("Preferences and hardware settings updated", "◈")
        self._refresh_live_telemetry()

    def closeEvent(self, event) -> None:
        if not self._is_force_quitting and config.get("general", "minimize_to_tray", False):
            event.ignore()
            self.hide()
            if self.tray_icon:
                self.tray_icon.showMessage(
                    "Project Dhatri",
                    "Dhatri is running in the background. Click the tray icon to restore.",
                    QSystemTrayIcon.MessageIcon.Information,
                    2500,
                )
            return

        self._initial_telemetry_timer.stop()
        self._telemetry_timer.stop()
        self._echo_unmute_timer.stop()
        self.chat_view.stop_timers()
        self.biometric_view.stop_preview()
        self.stop_vision()
        self.stop_listen()
        if self.brain_thread:
            self.brain_thread.stop()
        if self.speak_thread:
            self.speak_thread.stop()
        if self.tray_icon:
            self.tray_icon.hide()
        event.accept()
