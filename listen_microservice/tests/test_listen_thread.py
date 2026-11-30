import sys
import types
import unittest
from unittest.mock import patch

from PyQt6.QtWidgets import QApplication

from gui.threads.listen_thread import ListenThread


class TestListenThreadSupervisor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._app = QApplication.instance() or QApplication([])

    def test_restarts_crashed_worker_and_forwards_signals(self):
        calls = {"n": 0}

        def fake_worker(shutdown_event, state_queue, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                state_queue.put({"type": "WARN", "value": "test warning"})
                raise RuntimeError("Simulated crash")
            state_queue.put({"type": "STATE", "value": "WAKEWORD"})
            state_queue.put({"type": "TEXT", "value": "Hello world"})
            state_queue.put({"type": "MISSED", "value": "empty_transcription"})
            state_queue.put({"type": "DIAG", "value": {"active_device_name": "TestMic"}})
            shutdown_event.wait(2.0)

        fake_mod = types.ModuleType("listen_microservice.main")
        fake_mod.listen_worker = fake_worker

        states, texts, warns = [], [], []
        missed_count = {"n": 0}

        lt = ListenThread()
        lt.max_restarts = 2
        lt.state_signal.connect(states.append)
        lt.text_signal.connect(texts.append)
        lt.warn_signal.connect(warns.append)
        lt.missed_signal.connect(lambda: missed_count.__setitem__("n", missed_count["n"] + 1))

        with patch.dict(sys.modules, {"listen_microservice.main": fake_mod}):
            lt.start()
            import time
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not texts:
                self._app.processEvents()
                time.sleep(0.05)
            lt.stop()
            self._app.processEvents()

        self.assertGreaterEqual(calls["n"], 2)
        self.assertIn("RECOVERING", states)
        self.assertIn("WAKEWORD", states)
        self.assertEqual(texts, ["Hello world"])
        self.assertEqual(missed_count["n"], 1)
        self.assertEqual(lt.latest_diagnostics.get("active_device_name"), "TestMic")
        self.assertTrue(any("restarting" in w.lower() for w in warns))


if __name__ == "__main__":
    unittest.main()
