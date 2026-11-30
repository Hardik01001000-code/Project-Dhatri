import os
import unittest
from collections import defaultdict, deque
from functools import partial

import numpy as np

from listen_microservice.wake_word_detector import (
    AudioConditioner,
    WakeWordDetector,
    compute_rms,
)


class _StubOWW:
    def __init__(self, scores=None):
        self._scores = list(scores or [])
        self.models = {"dhatri": object()}
        self.prediction_buffer = defaultdict(partial(deque, maxlen=30))
        self.reset_called = 0
        self.predict_calls = 0

    def reset(self):
        self.reset_called += 1

    def predict(self, audio_np):
        self.predict_calls += 1
        if np.all(audio_np == 0):
            score = 0.0
        elif self._scores:
            score = float(self._scores.pop(0))
        else:
            score = 0.0
        self.prediction_buffer["dhatri"].append(score)
        return {"dhatri": score}


class TestAudioConditionerAndDetector(unittest.TestCase):
    def test_dc_blocker_removes_constant_bias_without_step_ringing(self):
        cond = AudioConditioner(sample_rate=16000, enabled=True)
        dc_only = np.full(1280, 350, dtype=np.int16)
        out = cond.process(dc_only)
        self.assertLess(float(np.max(np.abs(out))), 5.0)
        self.assertLess(compute_rms(out), 2.0)

    def test_patience_and_double_trigger_guard_and_no_reset(self):
        # Single spike (0.9) should NOT fire with patience=2;
        # Two frames (0.85, 0.90) SHOULD fire;
        # Latched tail (0.95, 0.90) must NOT re-trigger until < 0.10 for 3 frames
        scores = [0.90, 0.02, 0.85, 0.90, 0.95, 0.90, 0.05, 0.02, 0.01, 0.88, 0.91]
        stub = _StubOWW(scores=scores)
        det = WakeWordDetector(
            model_spec="dhatri.onnx",
            threshold=0.3,
            patience_frames=2,
            cooldown_sec=0.0,
            model_factory=lambda **kw: stub,
        )
        self.assertEqual(stub.reset_called, 0)
        self.assertEqual(stub.predict_calls, 16)  # Clean flush on init

        chunk = np.ones(1280, dtype=np.int16) * 50
        results = [det.feed_chunk(chunk) for _ in scores]
        triggered_indices = [i for i, r in enumerate(results) if r is not None]
        self.assertEqual(triggered_indices, [3, 10])
        self.assertEqual(stub.reset_called, 0)

    def test_cooldown_blocks_immediate_retrigger(self):
        stub = _StubOWW(scores=[0.9, 0.9, 0.01, 0.01, 0.01, 0.9, 0.9])
        det = WakeWordDetector(
            threshold=0.3,
            patience_frames=2,
            cooldown_sec=10.0,
            model_factory=lambda **kw: stub,
        )
        chunk = np.ones(1280, dtype=np.int16) * 50
        self.assertIsNone(det.feed_chunk(chunk))
        self.assertIsNotNone(det.feed_chunk(chunk))
        det.start_cooldown()
        for _ in range(5):
            self.assertIsNone(det.feed_chunk(chunk))

    def test_phantom_trigger_auto_raise(self):
        stub = _StubOWW()
        det = WakeWordDetector(
            threshold=0.3,
            phantom_auto_raise=True,
            model_factory=lambda **kw: stub,
        )
        self.assertIsNone(det.record_outcome(was_empty=True))
        self.assertIsNone(det.record_outcome(was_empty=True))
        warn = det.record_outcome(was_empty=True)
        self.assertIsNotNone(warn)
        self.assertAlmostEqual(det.effective_threshold, 0.35, places=3)
        det.record_outcome(was_empty=False)
        self.assertAlmostEqual(det.effective_threshold, 0.30, places=3)

    def test_real_dhatri_onnx_under_dc_and_noise_with_conditioner(self):
        base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_path = os.path.join(base, "models", "dhatri.onnx")
        sample_path = os.path.join(base, "user_samples", "dhatri_01.wav")
        if not (os.path.exists(model_path) and os.path.exists(sample_path)):
            self.skipTest("Local dhatri.onnx or user_samples not present")

        import wave
        with wave.open(sample_path, "rb") as wf:
            raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)

        # Simulate quiet voice (0.2x) + DC bias (+300) + ambient noise (150 RMS)
        np.random.seed(42)
        degraded = np.clip(
            raw.astype(np.float32) * 0.2
            + 300.0
            + np.random.normal(0, 150.0, len(raw)),
            -32768,
            32767,
        ).astype(np.int16)
        seq = np.concatenate([degraded, np.zeros(16000, dtype=np.int16)])

        cond = AudioConditioner(sample_rate=16000, enabled=True)
        det = WakeWordDetector(
            model_spec=model_path,
            threshold=0.3,
            vad_threshold=0.0,
            patience_frames=2,
            cooldown_sec=0.0,
        )
        hits = []
        for i in range(0, len(seq) - 1279, 1280):
            c = cond.process(seq[i : i + 1280])
            res = det.feed_chunk(c)
            if res is not None:
                hits.append(res)
        self.assertGreaterEqual(len(hits), 1)


if __name__ == "__main__":
    unittest.main()
