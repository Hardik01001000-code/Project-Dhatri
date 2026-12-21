"""Unit tests for Project Dhatri GUI service readiness, sizing, and widget hygiene."""

from __future__ import annotations

import os
import time
import unittest

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QScrollArea

from gui.components.chat_view import ChatView, CodeCardWidget
from gui.components.core_hud_view import CoreHudView
from gui.components.diagnostics_dialog import DiagnosticsView
from gui.components.face_enrollment_dialog import BiometricMatrixView
from gui.components.header_bar import HeaderBar
from gui.components.input_bar import InputBar
from gui.components.settings_dialog import SettingsDialog, _is_whisper_model_cached_fast
from gui.components.vision_panel import VisionPanel
from gui.service_state import ServiceStateStore, ServiceStatus, coerce_service_status
from gui.styles import DARK_THEME_QSS


class TestGuiServiceStatesAndPolish(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._app = QApplication.instance() or QApplication([])
        cls._app.setStyleSheet(DARK_THEME_QSS)

    def test_service_state_store_transitions_and_counts(self) -> None:
        store = ServiceStateStore()
        events = []
        store.state_changed.connect(lambda sid, st, det: events.append((sid, st, det)))

        self.assertEqual(store.online_counts(), (0, 4))
        self.assertEqual(store.status("vision"), ServiceStatus.OFFLINE)
        self.assertEqual(store.status("brain"), ServiceStatus.LOADING)

        changed = store.set_state("vision", "starting", "Loading camera...")
        self.assertTrue(changed)
        self.assertEqual(store.status("vision"), ServiceStatus.LOADING)
        self.assertEqual(store.online_counts(), (0, 4))

        # Identical update should not emit duplicate event
        self.assertFalse(store.set_state("vision", ServiceStatus.LOADING, "Loading camera..."))

        store.set_state("vision", "ONLINE", "Live")
        store.set_state("brain", "online", "Ollama ready")
        self.assertEqual(store.online_counts(), (2, 4))
        self.assertEqual(coerce_service_status("MIC_ERROR"), ServiceStatus.ERROR)
        self.assertEqual(coerce_service_status("muted_lazy"), ServiceStatus.MUTED_LAZY)
        self.assertGreaterEqual(len(events), 3)

    def test_header_bar_service_grey_out_and_fixed_pill_height(self) -> None:
        hb = HeaderBar()
        self.assertEqual(hb.status_pill.height(), 22)
        hb.set_service_state("vision", ServiceStatus.OFFLINE, "Stopped")
        self.assertEqual(hb.vision_btn.property("serviceState"), "offline")
        self.assertIn("VISION", hb.vision_btn.text())

        hb.set_service_state("vision", ServiceStatus.LOADING, "Starting...")
        self.assertEqual(hb.vision_btn.property("serviceState"), "loading")

        hb.set_service_state("vision", ServiceStatus.ONLINE, "Live")
        self.assertEqual(hb.vision_btn.property("serviceState"), "online")

        hb.set_service_state("speak", ServiceStatus.MUTED_LAZY, "Deferred")
        hb.set_mute_checked(True)
        self.assertEqual(hb.mute_btn.property("serviceState"), "muted")
        self.assertLessEqual(hb.minimumSizeHint().width(), 960)
        hb.deleteLater()

    def test_vision_panel_disables_pop_until_online_and_no_fake_live(self) -> None:
        vp = VisionPanel()
        self.assertFalse(vp.popout_btn.isEnabled())
        self.assertFalse(vp.video_label._is_live)
        self.assertEqual(vp.video_label._fps_text, "OFFLINE")

        vp.set_status_state("LOADING", "Loading models...")
        self.assertFalse(vp.popout_btn.isEnabled())
        self.assertFalse(vp.video_label._is_live)

        vp.set_status_state("ONLINE", "Live")
        self.assertTrue(vp.popout_btn.isEnabled())
        self.assertTrue(vp.video_label._is_live)

        vp.set_detached_state(True)
        self.assertFalse(vp.popout_btn.isEnabled())
        vp.deleteLater()

    def test_input_bar_focus_property_and_no_empty_scrollbar(self) -> None:
        ib = InputBar()
        self.assertEqual(ib.text_input.verticalScrollBarPolicy(), Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        ib._on_input_focus_changed(True)
        self.assertTrue(ib.capsule.property("focused"))
        ib._on_input_focus_changed(False)
        self.assertFalse(ib.capsule.property("focused"))

        ib.set_brain_service_status(ServiceStatus.LOADING, "Starting")
        self.assertIn("warming up", ib.text_input.placeholderText().lower())
        ib.set_brain_service_status(ServiceStatus.ONLINE, "Ready")
        self.assertNotIn("warming up", ib.text_input.placeholderText().lower())
        ib.deleteLater()

    def test_chat_code_card_preserves_plain_text_angle_brackets(self) -> None:
        cv = ChatView()
        cv.add_user_message("Test <tag> & value")
        cv.add_ai_message("```cpp\nstd::vector<int> v;\n```")
        cards = cv.findChildren(CodeCardWidget)
        self.assertEqual(len(cards), 1)
        self.assertIn("<int>", cards[0].code_text)
        self.assertTrue(cv.empty_hint.isHidden())
        cv.clear_chat()
        self.assertFalse(cv.has_messages)
        self.assertFalse(cv.empty_hint.isHidden())
        cv.deleteLater()

    def test_views_fit_minimum_window_size(self) -> None:
        ch = CoreHudView()
        dv = DiagnosticsView()
        bv = BiometricMatrixView(auto_init=False)
        # Ensure minimum width of every workspace view respects MainWindow 980px min width
        self.assertLessEqual(ch.minimumSizeHint().width(), 980, f"CoreHudView={ch.minimumSizeHint()}")
        self.assertLessEqual(dv.minimumSizeHint().width(), 980, f"DiagnosticsView={dv.minimumSizeHint()}")
        self.assertLessEqual(bv.minimumSizeHint().width(), 980, f"BiometricMatrixView={bv.minimumSizeHint()}")
        ch.deleteLater()
        dv.deleteLater()
        bv.deleteLater()

    def test_diagnostics_honest_initial_state_no_fake_bars(self) -> None:
        dv = DiagnosticsView()
        dv.refresh_diagnostics()
        self.assertIn("0 / 4", dv.mesh_status_lbl.text())
        self.assertTrue(dv.token_bars._idle)
        self.assertEqual(dv.vocal_meter._ratio, 0.0)
        self.assertNotIn("CHROMADB", dv.findChildren(type(dv.mesh_status_lbl))[0].text().upper())
        dv.deleteLater()

    def test_settings_dialog_scroll_areas_and_fast_open(self) -> None:
        t0 = time.monotonic()
        dlg = SettingsDialog()
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 3.0, f"SettingsDialog took {elapsed:.2f}s to open!")
        self.assertEqual(dlg.tabs.count(), 5)
        for i in range(dlg.tabs.count()):
            self.assertIsInstance(dlg.tabs.widget(i), QScrollArea)
        # Verify ampersand escaping
        self.assertFalse(_is_whisper_model_cached_fast("nonexistent-model", os.path.dirname(__file__)))
        dlg.reject()
        dlg.deleteLater()


if __name__ == "__main__":
    unittest.main()
