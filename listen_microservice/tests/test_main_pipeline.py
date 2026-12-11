import queue
import threading
import unittest
from unittest.mock import patch

import numpy as np

from listen_microservice.main import _ListenPipeline, _await_transcription


class _FakeTimeoutFuture:
    def done(self):
        return False

    def result(self):
        return "", False


class _FakeDrainStream:
    def __init__(self):
        self.drain_calls = 0

    def drain(self):
        self.drain_calls += 1


class TestMainPipelineHelpers(unittest.TestCase):
    def test_await_transcription_drains_and_times_out(self):
        stream_mgr = _FakeDrainStream()
        shutdown = threading.Event()
        text, was_err, timed_out = _await_transcription(
            _FakeTimeoutFuture(), stream_mgr, shutdown, timeout_sec=0.12
        )
        self.assertEqual(text, "")
        self.assertTrue(was_err)
        self.assertTrue(timed_out)
        self.assertGreaterEqual(stream_mgr.drain_calls, 1)

    def test_listen_pipeline_wakeword_to_text_flow(self):
        shutdown = threading.Event()
        state_q = queue.Queue()
        mute = threading.Event()

        class FakeStreamMgr:
            def __init__(self, **kw):
                self.active_name = "Realtek Mic"
                self.reconnect_count = 0
                self._n = 0

            def open_stream(self):
                return True

            def read_chunk(self, size):
                self._n += 1
                if self._n > 20:
                    shutdown.set()
                    return None
                return np.full(size, 400, dtype=np.int16).tobytes()

            def drain(self):
                pass

            def close(self):
                pass

        class FakeDetector:
            def __init__(self, **kw):
                self.active_model_name = "dhatri"
                self.active_model_display = "DHATRI"
                self.init_warning = None
                self.effective_threshold = 0.3
                self._fired = False

            def get_wake_word_aliases(self):
                return ("dhatri",)

            def feed_chunk(self, pcm, debug_log=False, threshold_override=None):
                if not self._fired:
                    self._fired = True
                    return ("dhatri", 0.92)
                return None

            def start_cooldown(self):
                pass

            def flush(self):
                pass

            def record_outcome(self, was_empty):
                return None

        class FakeRecorder:
            def __init__(self, **kw):
                self.ambient_noise_floor = 50.0
                self._calls = 0

            def update_noise_floor(self, rms):
                pass

            def start_recording(self, pre):
                self._calls = 0

            def abort(self):
                pass

            def feed_chunk(self, raw, cond):
                from listen_microservice.speech_recorder import RecordingStatus
                self._calls += 1
                if self._calls >= 3:
                    return RecordingStatus.SILENCE_TIMEOUT, 300.0
                return RecordingStatus.RECORDING, 300.0

            def finalize(self):
                return [np.full(8000, 400, dtype=np.int16).tobytes()], None, 1.0

        class FakeTranscriber:
            def __init__(self, **kw):
                from listen_microservice.transcriber import ModelStatus
                self.status = ModelStatus.LOADED

            def load_model_async(self):
                pass

            def start_transcription(self, chunks):
                from concurrent.futures import Future
                f = Future()
                f.set_result(("Open diagnostics", False))
                shutdown.set()
                return f

            def shutdown(self):
                pass

        with (
            patch("listen_microservice.main.StreamManager", FakeStreamMgr),
            patch("listen_microservice.main.WakeWordDetector", FakeDetector),
            patch("listen_microservice.main.SpeechRecorder", FakeRecorder),
            patch("listen_microservice.main.Transcriber", FakeTranscriber),
        ):
            pipe = _ListenPipeline(
                shutdown_event=shutdown,
                state_queue=state_q,
                mute_event=mute,
                input_device_index=None,
                wake_word_threshold=0.3,
                silence_threshold=1.4,
                min_speech_rms=180.0,
                options={},
            )
            pipe.run()

        msgs = []
        while not state_q.empty():
            msgs.append(state_q.get_nowait())
        types_vals = [(m["type"], m["value"]) for m in msgs]
        self.assertIn(("STATE", "WAKEWORD"), types_vals)
        self.assertIn(("STATE", "RECORDING"), types_vals)
        self.assertIn(("STATE", "PROCESSING"), types_vals)
        self.assertIn(("TEXT", "Open diagnostics"), types_vals)

    def test_mute_abort_triggers_cooldown_and_below_noise_floor_no_warn_spam(self):
        shutdown = threading.Event()
        state_q = queue.Queue()
        mute = threading.Event()

        aborted = {"n": 0}
        cooldowns = {"n": 0}
        outcomes = []

        class FakeStreamMgr:
            def __init__(self, **kw):
                self.active_name = "Realtek Mic"
                self.reconnect_count = 0

            def open_stream(self):
                return True

            def read_chunk(self, size):
                return np.full(size, 50, dtype=np.int16).tobytes()

            def drain(self):
                pass

            def close(self):
                pass

        class FakeDetector:
            def __init__(self, **kw):
                self.active_model_name = "dhatri"
                self.active_model_display = "DHATRI"
                self.init_warning = None
                self.effective_threshold = 0.3
                self._step = 0

            def get_wake_word_aliases(self):
                return ("dhatri",)

            def feed_chunk(self, pcm, debug_log=False, threshold_override=None):
                self._step += 1
                if self._step == 1:
                    return ("dhatri", 0.85)
                return None

            def start_cooldown(self):
                cooldowns["n"] += 1
                mute.clear()
                shutdown.set()

            def flush(self):
                pass

            def record_outcome(self, was_empty):
                outcomes.append(was_empty)
                return None

        class FakeRecorder:
            def __init__(self, **kw):
                self.ambient_noise_floor = 50.0

            def update_noise_floor(self, rms):
                pass

            def start_recording(self, pre):
                mute.set()

            def abort(self):
                aborted["n"] += 1

            def feed_chunk(self, raw, cond):
                from listen_microservice.speech_recorder import RecordingStatus
                return RecordingStatus.SILENCE_TIMEOUT, 40.0

            def finalize(self):
                return [], "Recording discarded — audio was below noise floor.", 0.5

        class FakeTranscriber:
            def __init__(self, **kw):
                from listen_microservice.transcriber import ModelStatus
                self.status = ModelStatus.LOADED

            def load_model_async(self):
                pass

            def shutdown(self):
                pass

        with (
            patch("listen_microservice.main.StreamManager", FakeStreamMgr),
            patch("listen_microservice.main.WakeWordDetector", FakeDetector),
            patch("listen_microservice.main.SpeechRecorder", FakeRecorder),
            patch("listen_microservice.main.Transcriber", FakeTranscriber),
        ):
            pipe = _ListenPipeline(
                shutdown_event=shutdown,
                state_queue=state_q,
                mute_event=mute,
                input_device_index=None,
                wake_word_threshold=0.3,
                silence_threshold=1.4,
                min_speech_rms=180.0,
                options={"barge_in_enabled": False},
            )
            pipe.run()

        self.assertGreaterEqual(aborted["n"], 1)
        self.assertGreaterEqual(cooldowns["n"], 1)
        msgs = []
        while not state_q.empty():
            msgs.append(state_q.get_nowait())
        self.assertFalse(any(m["type"] == "STATE" and m["value"] == "PROCESSING" for m in msgs))
        self.assertFalse(any(m["type"] == "WARN" and "discarded" in str(m["value"]) for m in msgs))

        # Also check phantom below-noise-floor discard directly on _finish_recording
        pipe.recorder = FakeRecorder()
        pipe.detector = FakeDetector()
        pipe._finish_recording()
        self.assertEqual(pipe.diagnostics.false_triggers, 1)
        self.assertEqual(outcomes, [True])
        msgs2 = []
        while not state_q.empty():
            msgs2.append(state_q.get_nowait())
        self.assertFalse(any(m["type"] == "WARN" and "discarded" in str(m["value"]) for m in msgs2))


if __name__ == "__main__":
    unittest.main()
