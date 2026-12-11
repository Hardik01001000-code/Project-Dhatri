import queue
import threading
import time
import types
import unittest
from unittest.mock import patch

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import QApplication

from gui.main_window import MainWindow


class _FakeBrain(QObject):
    request_token = pyqtSignal(int, str)
    request_sentence = pyqtSignal(int, str)
    request_complete = pyqtSignal(int, str)
    request_cancelled = pyqtSignal(int)
    request_error = pyqtSignal(int, str)

    def __init__(self):
        super().__init__()
        self.req_id = 0
        self.cancel_calls = 0

    def start(self):
        pass

    def stop(self):
        pass

    def process(self, text):
        self.req_id += 1
        return self.req_id

    def cancel_current(self):
        self.cancel_calls += 1
        return self.req_id


class _FakeSpeak(QObject):
    speaking_started = pyqtSignal()
    speaking_finished = pyqtSignal()
    speaking_rms = pyqtSignal(float)

    def __init__(self):
        super().__init__()
        self.is_muted = False
        self.is_speaking = False
        self.text_queue = queue.Queue()
        self.player = types.SimpleNamespace(is_busy=False)
        self.interrupt_calls = 0
        self.spoken = []

    def start(self):
        pass

    def stop(self):
        pass

    def is_active(self):
        return (
            not self.is_muted
            and (self.is_speaking or self.player.is_busy or not self.text_queue.empty())
        )

    def reset_interrupt(self):
        pass

    def speak(self, sentence):
        self.spoken.append(sentence)
        self.text_queue.put((1, sentence))

    def interrupt(self):
        self.interrupt_calls += 1
        self.is_speaking = False
        self.player.is_busy = False
        while not self.text_queue.empty():
            self.text_queue.get_nowait()

    def set_muted(self, muted):
        self.is_muted = bool(muted)


class _FakeListen(QObject):
    state_signal = pyqtSignal(str)
    rms_signal = pyqtSignal(float)
    text_signal = pyqtSignal(str)
    error_signal = pyqtSignal(str)
    warn_signal = pyqtSignal(str)
    missed_signal = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.mute_event = threading.Event()

    def start(self):
        pass

    def stop(self):
        pass

    def isRunning(self):
        return False

    def set_echo_mute(self, muted):
        if muted:
            self.mute_event.set()
        else:
            self.mute_event.clear()


class TestMainWindowEchoAndBargeIn(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication([])

    def _build_window(self, barge_in_enabled=False):
        with (
            patch("gui.main_window.BrainThread", _FakeBrain),
            patch("gui.main_window.SpeakThread", _FakeSpeak),
            patch("gui.main_window.ListenThread", _FakeListen),
            patch("gui.main_window.QSystemTrayIcon.isSystemTrayAvailable", return_value=False),
            patch(
                "gui.main_window.config.get",
                side_effect=lambda sec, key, default=None: (
                    barge_in_enabled
                    if (sec == "audio" and key == "barge_in_enabled")
                    else default
                ),
            ),
        ):
            win = MainWindow()
        self.notices = []
        win.chat_view.add_system_notice = lambda msg, icon="": self.notices.append(msg)
        return win

    def test_recording_state_does_not_interrupt_when_barge_in_disabled(self):
        win = self._build_window(barge_in_enabled=False)
        try:
            win.handle_user_prompt("Explain gravity")
            req_id = win._active_brain_req_id
            self.assertTrue(win._brain_busy)
            self.assertTrue(win.listen_thread.mute_event.is_set())

            win._on_brain_sentence(req_id, "Gravity pulls mass together.")
            win.speak_thread.is_speaking = True

            win.handle_listen_state("RECORDING")

            self.assertEqual(win.speak_thread.interrupt_calls, 0)
            self.assertEqual(win.brain_thread.cancel_calls, 0)
            self.assertTrue(win._brain_busy)
            self.assertEqual(self.notices, [])
        finally:
            win._echo_unmute_timer.stop()
            win.close()

    def test_echo_mute_survives_inter_sentence_gap_and_unmutes_after_idle(self):
        win = self._build_window(barge_in_enabled=False)
        try:
            win.handle_user_prompt("Tell me two facts")
            req_id = win._active_brain_req_id
            self.assertTrue(win.listen_thread.mute_event.is_set())

            # Sentence 1 finishes before Sentence 2 arrives while Brain is still generating
            win._on_brain_sentence(req_id, "First fact.")
            win.speak_thread.text_queue.get_nowait()
            win.speak_thread.is_speaking = False
            win._on_speaking_finished()

            # Even if debounce timer fires, mic MUST stay muted while _brain_busy is True
            win._safe_unmute()
            self.assertTrue(win.listen_thread.mute_event.is_set())

            # Once Brain completes and Speak is idle, unmute happens after debounce delay
            win._on_brain_response_complete(req_id, "First fact. Second fact.")
            self.assertTrue(win.listen_thread.mute_event.is_set())

            deadline = time.monotonic() + 1.2
            while time.monotonic() < deadline and win.listen_thread.mute_event.is_set():
                self._app.processEvents()
                time.sleep(0.03)
            self.assertFalse(win.listen_thread.mute_event.is_set())
        finally:
            win._echo_unmute_timer.stop()
            win.close()

    def test_barge_in_enabled_interrupts_active_brain_and_speak(self):
        win = self._build_window(barge_in_enabled=True)
        try:
            win.handle_user_prompt("Hello")
            win.speak_thread.is_speaking = True
            win.handle_listen_state("RECORDING")

            self.assertEqual(win.speak_thread.interrupt_calls, 1)
            self.assertEqual(win.brain_thread.cancel_calls, 1)
            self.assertFalse(win._brain_busy)
            self.assertTrue(any("Speech stopped" in n for n in self.notices))
        finally:
            win._echo_unmute_timer.stop()
            win.close()


if __name__ == "__main__":
    unittest.main()
