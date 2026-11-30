import unittest

import numpy as np

from listen_microservice.speech_recorder import RecordingStatus, SpeechRecorder


class _StubVad:
    def __init__(self, speech_flags=None):
        self._flags = list(speech_flags or [])

    def is_speech(self, pcm_bytes, sample_rate):
        if self._flags:
            return bool(self._flags.pop(0))
        return False


class TestSpeechRecorder(unittest.TestCase):
    def test_adaptive_noise_floor_scales_min_rms(self):
        rec = SpeechRecorder(
            min_speech_rms=150.0,
            adaptive_noise_floor=True,
            noise_floor_window_chunks=20,
            vad_instance=_StubVad(),
        )
        for _ in range(15):
            rec.update_noise_floor(120.0)
        self.assertAlmostEqual(rec.ambient_noise_floor, 120.0, places=1)
        self.assertAlmostEqual(rec.effective_min_speech_rms, 300.0, places=1)

    def test_silence_timeout_after_speech_and_finalize_returns_audio(self):
        # 5 grace frames + 2 speech frames + silence frames (> 0.3s = 10 frames)
        flags = [False] * 5 + [True, True] + [False] * 15
        rec = SpeechRecorder(
            silence_threshold=0.3,
            wait_for_speech_threshold=1.0,
            min_speech_rms=100.0,
            adaptive_noise_floor=False,
            vad_instance=_StubVad(flags),
        )
        pre = [np.full(1280, 500, dtype=np.int16).tobytes()]
        rec.start_recording(pre)

        loud = np.full(480, 600, dtype=np.int16)
        quiet = np.full(480, 20, dtype=np.int16)

        status = RecordingStatus.RECORDING
        for idx in range(len(flags)):
            arr = loud if (5 <= idx <= 6) else quiet
            status, _ = rec.feed_chunk(arr.tobytes(), arr)
            if status != RecordingStatus.RECORDING:
                break

        self.assertEqual(status, RecordingStatus.SILENCE_TIMEOUT)
        chunks, discard_reason, dur = rec.finalize()
        self.assertIsNone(discard_reason)
        self.assertGreater(len(chunks), 1)
        self.assertGreater(dur, 0.3)

    def test_finalize_discards_noise_below_floor(self):
        rec = SpeechRecorder(
            silence_threshold=0.3,
            wait_for_speech_threshold=0.3,
            min_speech_rms=200.0,
            adaptive_noise_floor=True,
            vad_instance=_StubVad([False] * 20),
        )
        for _ in range(15):
            rec.update_noise_floor(100.0)

        rec.start_recording([np.full(1280, 300, dtype=np.int16).tobytes()])
        low = np.full(480, 40, dtype=np.int16)
        for _ in range(12):
            status, _ = rec.feed_chunk(low.tobytes(), low)
            if status != RecordingStatus.RECORDING:
                break

        chunks, reason, _ = rec.finalize()
        self.assertEqual(chunks, [])
        self.assertIsNotNone(reason)
        self.assertIn("noise floor", reason)


if __name__ == "__main__":
    unittest.main()
