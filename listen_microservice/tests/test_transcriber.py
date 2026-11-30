import time
import unittest

import numpy as np

from listen_microservice.transcriber import (
    ModelStatus,
    Transcriber,
    clean_transcribed_prompt,
    is_hallucination,
)


class _StubSegment:
    def __init__(self, text, no_speech_prob=0.1):
        self.text = text
        self.no_speech_prob = no_speech_prob


class _StubInfo:
    def __init__(self, lang="en", prob=0.99):
        self.language = lang
        self.language_probability = prob


class _FakeWhisper:
    def __init__(self, text="What time is it?", delay=0.0, prob=0.99):
        self._text = text
        self._delay = delay
        self._prob = prob

    def transcribe(self, audio, **kwargs):
        if self._delay > 0:
            time.sleep(self._delay)
        return [_StubSegment(self._text)], _StubInfo(prob=self._prob)


class TestTranscriber(unittest.TestCase):
    def test_clean_transcribed_prompt_variants(self):
        self.assertEqual(clean_transcribed_prompt(""), "")
        self.assertEqual(clean_transcribed_prompt("Dhatri."), "")
        self.assertEqual(clean_transcribed_prompt("Hey Dhathri, open settings"), "Open settings")
        self.assertEqual(clean_transcribed_prompt("Dadri: what is the time"), "What is the time")
        self.assertEqual(
            clean_transcribed_prompt("The three body problem"),
            "The three body problem",
        )
        self.assertEqual(clean_transcribed_prompt("That tree is huge"), "That tree is huge")
        self.assertEqual(
            clean_transcribed_prompt("Hey Jarvis, play music", extra_wake_words=["hey jarvis"]),
            "Play music",
        )

    def test_hallucination_filters(self):
        self.assertTrue(is_hallucination("Thanks for watching.", 1.5))
        self.assertTrue(is_hallucination("the the the the", 2.0))
        self.assertTrue(is_hallucination(" ".join(["word"] * 220), 2.0))
        self.assertFalse(is_hallucination("Open the browser please", 2.0))

    def test_transcriber_state_machine_and_lazy_retry(self):
        attempts = {"n": 0}

        def factory(*args, **kwargs):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("Transient load error")
            return _FakeWhisper("Dhatri, tell me a joke")

        t = Transcriber(
            max_load_failures=3,
            whisper_factory=factory,
        )
        t.load_model_async()
        time.sleep(0.15)
        self.assertEqual(t.status, ModelStatus.FAILED)

        audio = [np.random.randint(-1000, 1000, 8000, dtype=np.int16).tobytes()]
        fut = t.start_transcription(audio)
        text, was_err = fut.result(timeout=5.0)
        self.assertFalse(was_err)
        self.assertEqual(text, "Tell me a joke")
        self.assertEqual(t.status, ModelStatus.LOADED)
        t.shutdown()

    def test_permanent_failure_emits_error(self):
        events = []

        def always_fail(*args, **kwargs):
            raise RuntimeError("Missing model")

        t = Transcriber(
            max_load_failures=2,
            event_callback=lambda m, v: events.append((m, v)),
            whisper_factory=always_fail,
        )
        t._load_model_worker()
        self.assertEqual(t.status, ModelStatus.FAILED)
        t._load_model_worker()
        self.assertEqual(t.status, ModelStatus.PERMANENTLY_FAILED)
        self.assertTrue(any(m == "ERROR" for m, _ in events))
        t.shutdown()

    def test_timeout_detection_on_slow_whisper(self):
        t = Transcriber(
            timeout_sec=1.0,
            whisper_factory=lambda *a, **k: _FakeWhisper("Slow response", delay=0.4),
        )
        t._load_model_worker()
        audio = [np.random.randint(-1000, 1000, 8000, dtype=np.int16).tobytes()]
        fut = t.start_transcription(audio)
        self.assertFalse(fut.done())
        text, was_err = fut.result(timeout=2.0)
        self.assertFalse(was_err)
        self.assertEqual(text, "Slow response")
        t.shutdown()


if __name__ == "__main__":
    unittest.main()
