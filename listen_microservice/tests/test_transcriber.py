import os
import tempfile
import time
import unittest

import numpy as np

from listen_microservice.transcriber import (
    ModelStatus,
    Transcriber,
    clean_transcribed_prompt,
    is_hallucination,
    resolve_whisper_model_path,
    select_stt_runtime,
)


class _StubSegment:
    def __init__(self, text, no_speech_prob=0.1):
        self.text = text
        self.no_speech_prob = no_speech_prob


class _StubInfo:
    def __init__(self, lang="en", prob=0.99, all_probs=None):
        self.language = lang
        self.language_probability = prob
        self.all_language_probs = all_probs


class _FakeWhisper:
    def __init__(self, text="What time is it?", delay=0.0, prob=0.99, lang="en", all_probs=None):
        self._text = text
        self._delay = delay
        self._prob = prob
        self._lang = lang
        self._all_probs = all_probs
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        if self._delay > 0:
            time.sleep(self._delay)
        return [_StubSegment(self._text)], _StubInfo(
            lang=self._lang, prob=self._prob, all_probs=self._all_probs
        )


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

    def test_resolve_whisper_model_path_supports_turbo_repo(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            snap = os.path.join(
                tmpdir,
                "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo",
                "snapshots",
                "rev1",
            )
            os.makedirs(snap, exist_ok=True)
            with open(os.path.join(snap, "model.bin"), "wb") as handle:
                handle.write(b"ct2")
            self.assertEqual(
                resolve_whisper_model_path("large-v3-turbo", tmpdir),
                snap,
            )

    def test_select_stt_runtime_vram_tiers_and_offline_fallback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for repo in (
                "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo",
                "models--Systran--faster-whisper-small",
                "models--Systran--faster-whisper-base.en",
            ):
                snap = os.path.join(tmpdir, repo, "snapshots", "rev1")
                os.makedirs(snap, exist_ok=True)
                with open(os.path.join(snap, "model.bin"), "wb") as handle:
                    handle.write(b"ct2")

            orig_offline = os.environ.get("HF_HUB_OFFLINE")
            os.environ["HF_HUB_OFFLINE"] = "1"
            try:
                self.assertEqual(
                    select_stt_runtime(
                        stt_profile="auto",
                        model_size="base.en",
                        models_dir=tmpdir,
                        languages=("en", "te"),
                        cuda_probe_fn=lambda: (True, 2200),
                    ),
                    ("large-v3-turbo", "cuda", "int8"),
                )
                self.assertEqual(
                    select_stt_runtime(
                        stt_profile="auto",
                        model_size="base.en",
                        models_dir=tmpdir,
                        languages=("en", "te"),
                        cuda_probe_fn=lambda: (True, 1100),
                    ),
                    ("small", "cuda", "int8"),
                )
                self.assertEqual(
                    select_stt_runtime(
                        stt_profile="auto",
                        model_size="base.en",
                        models_dir=tmpdir,
                        languages=("en", "te"),
                        cuda_probe_fn=lambda: (False, 0),
                    ),
                    ("small", "cpu", "int8"),
                )
            finally:
                if orig_offline is None:
                    os.environ.pop("HF_HUB_OFFLINE", None)
                else:
                    os.environ["HF_HUB_OFFLINE"] = orig_offline

    def test_multilingual_code_switching_low_prob_and_slang_hotwords(self):
        fake_model = _FakeWhisper(
            text="Dhatri, know cap రేపు 5pm ki meeting పెట్టు",
            lang="te",
            prob=0.34,
        )
        t = Transcriber(
            model_size="small",
            stt_languages=("en", "te"),
            stt_slang_hotwords_enabled=True,
            stt_custom_hotwords=("macha",),
            whisper_factory=lambda *a, **k: fake_model,
        )
        t._load_model_worker()
        audio = [np.random.randint(-1000, 1000, 8000, dtype=np.int16).tobytes()]
        text, was_err = t.start_transcription(audio).result(timeout=2.0)
        self.assertFalse(was_err)
        self.assertEqual(text, "no cap రేపు 5pm ki meeting పెట్టు")
        self.assertEqual(t.last_detected_language, "te")
        self.assertIsNone(fake_model.calls[0]["language"])
        self.assertIn("rizz", fake_model.calls[0]["hotwords"])
        self.assertIn("macha", fake_model.calls[0]["hotwords"])
        t.shutdown()

    def test_disallowed_detected_language_retries_with_best_allowed(self):
        fake_model = _FakeWhisper(
            text="Repu morning alarm pettu",
            lang="ml",
            prob=0.45,
            all_probs=[("ml", 0.45), ("te", 0.35), ("en", 0.15)],
        )
        t = Transcriber(
            model_size="small",
            stt_languages=("en", "te"),
            whisper_factory=lambda *a, **k: fake_model,
        )
        t._load_model_worker()
        audio = [np.random.randint(-1000, 1000, 8000, dtype=np.int16).tobytes()]
        text, was_err = t.start_transcription(audio).result(timeout=2.0)
        self.assertFalse(was_err)
        self.assertEqual(text, "Repu morning alarm pettu")
        self.assertEqual(len(fake_model.calls), 2)
        self.assertEqual(fake_model.calls[1]["language"], "te")
        t.shutdown()

    def test_unicode_wake_word_strip_and_repetition_filter(self):
        self.assertEqual(clean_transcribed_prompt("ధాత్రి, రేపు 6 గంటలకు"), "రేపు 6 గంటలకు")
        self.assertEqual(clean_transcribed_prompt("హే ధాత్రి, రేపు రా"), "రేపు రా")
        self.assertEqual(clean_transcribed_prompt("अरे दाद्री — कल मिलो"), "कल मिलो")
        self.assertTrue(is_hallucination("రేపు రేపు రేపు రేపు", 2.0))

    def test_language_scoped_hotwords_prevent_indic_truncation(self):
        t_te = Transcriber(
            model_size="small",
            stt_languages=("en", "te"),
            stt_slang_hotwords_enabled=True,
            wake_word_aliases=("dhatri", "dhathri", "dhadri", "dadri", "daudry", "dathri"),
            whisper_factory=lambda *a, **k: _FakeWhisper(),
        )
        self.assertIn("repu", t_te.hotwords_text)
        self.assertIn("eeroju", t_te.hotwords_text)
        self.assertIn("macha", t_te.hotwords_text)
        self.assertIn("rizz", t_te.hotwords_text)
        self.assertNotIn("bhai", t_te.hotwords_text)
        self.assertNotIn("kal", t_te.hotwords_text.split(", "))
        t_te.shutdown()

        t_all = Transcriber(
            model_size="small",
            stt_languages=("en", "te", "hi"),
            stt_slang_hotwords_enabled=True,
            whisper_factory=lambda *a, **k: _FakeWhisper(),
        )
        self.assertIn("repu", t_all.hotwords_text)
        self.assertIn("kal", t_all.hotwords_text)
        t_all.shutdown()

    def test_without_timestamps_and_contextual_hallucination_handling(self):
        fake_model = _FakeWhisper(text="Dhatri, thank you", lang="en", prob=0.98)
        t = Transcriber(
            model_size="small",
            stt_languages=("en", "te"),
            stt_without_timestamps=True,
            whisper_factory=lambda *a, **k: fake_model,
        )
        t._load_model_worker()
        audio = [np.random.randint(-1000, 1000, 16000, dtype=np.int16).tobytes()]  # 1.0s at 16 kHz
        text, was_err = t.start_transcription(audio).result(timeout=2.0)
        self.assertFalse(was_err)
        self.assertEqual(text, "Thank you")
        self.assertTrue(fake_model.calls[0]["without_timestamps"])
        self.assertFalse(is_hallucination("thank you", 1.2, avg_no_speech_prob=0.1))
        self.assertTrue(is_hallucination("thank you", 1.2, avg_no_speech_prob=0.75))
        t.shutdown()

    def test_slang_replacements_diag_refresh_and_vram_cleanup(self):
        events = []
        fake_model = _FakeWhisper(
            text="Dhatri, de lulu skippidy brain rod నో క్యాప్",
            lang="en",
            prob=0.95,
        )
        t = Transcriber(
            model_size="small",
            stt_languages=("en", "te"),
            stt_slang_hotwords_enabled=True,
            event_callback=lambda m, v: events.append((m, v)),
            whisper_factory=lambda *a, **k: fake_model,
        )
        t._load_model_worker()
        self.assertIn(("DIAG_REFRESH", "model_loaded"), events)
        audio = [np.random.randint(-1000, 1000, 16000, dtype=np.int16).tobytes()]
        text, was_err = t.start_transcription(audio).result(timeout=2.0)
        self.assertFalse(was_err)
        self.assertEqual(text, "delulu skibidi brainrot no cap")
        t.shutdown()
        self.assertIsNone(t._model)


if __name__ == "__main__":
    unittest.main()
