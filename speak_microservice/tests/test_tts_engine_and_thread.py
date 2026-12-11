import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from gui.threads.speak_thread import SpeakThread
from speak_microservice.tts_engine import TTSEngine, _scoped_ffmpeg_subprocess


class TestTTSEngineAndSpeakThread(unittest.TestCase):
    def test_scoped_ffmpeg_restores_subprocess_run_on_exception(self):
        orig = subprocess.run
        try:
            with _scoped_ffmpeg_subprocess():
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        self.assertIs(subprocess.run, orig)

    def test_should_clone_modes_and_similarity_bypass(self):
        import torch

        eng = TTSEngine.__new__(TTSEngine)
        eng.source_se = torch.tensor([1.0, 0.0, 0.0])

        eng.clone_mode = "auto"
        same_voice = torch.tensor([0.96, 0.1, 0.0])
        diff_voice = torch.tensor([0.2, 0.95, 0.1])
        self.assertFalse(eng._should_clone(same_voice))
        self.assertTrue(eng._should_clone(diff_voice))

        eng.clone_mode = "always"
        self.assertTrue(eng._should_clone(same_voice))

        eng.clone_mode = "off"
        self.assertFalse(eng._should_clone(diff_voice))

    def test_speak_thread_generation_id_and_voice_path_persistence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ext_voice = os.path.join(tmpdir, "custom_voice.wav")
            with open(ext_voice, "wb") as handle:
                handle.write(b"RIFF0000WAVEfmt ")

            with patch("gui.threads.speak_thread.config") as mock_cfg:
                mock_cfg.get.side_effect = lambda sec, key, default=None: default
                st = SpeakThread()
                st.set_voice(ext_voice)
                mock_cfg.set.assert_called_with("voice", "default_voice", os.path.abspath(ext_voice))

                gen_before = st._generation
                st.speak("Hello **Hardik**!")
                self.assertFalse(st.text_queue.empty())
                queued_gen, queued_txt = st.text_queue.queue[0]
                self.assertEqual(queued_gen, gen_before)
                self.assertEqual(queued_txt, "Hello Hardik!")

                st.interrupt()
                self.assertTrue(st.text_queue.empty())
                self.assertGreater(st._generation, gen_before)
                self.assertFalse(st._is_generation_valid(gen_before))
                self.assertTrue(st._is_generation_valid(st._generation))

                st.player.stop()

    def test_speak_thread_lazy_muted_defers_load_and_reloads_config(self):
        with patch("gui.threads.speak_thread.config") as mock_cfg:
            vals = {
                ("voice", "default_voice"): "default_voice.wav",
                ("voice", "is_muted"): True,
                ("brain", "lazy_load_tts_when_muted"): True,
            }
            mock_cfg.get.side_effect = lambda sec, key, default=None: vals.get((sec, key), default)
            st = SpeakThread()
            self.assertTrue(st.is_muted)
            self.assertIsNone(st.engine)
            self.assertEqual(st.get_diagnostics()["status"], "Muted (Lazy)")

            mock_cfg.get.side_effect = lambda sec, key, default=None: {
                ("audio", "output_device_index"): 3,
                ("audio", "output_device_name"): "Headphones",
                ("audio", "output_device_host_api"): 1,
                ("voice", "base_speaker"): "EN-Default",
                ("voice", "clone_mode"): "off",
                ("voice", "sdp_ratio"): 0.5,
                ("voice", "noise_scale"): 0.65,
                ("voice", "noise_scale_w"): 0.85,
                ("voice", "vc_tau"): 0.55,
            }.get((sec, key), default)

            called = {}

            class FakeEngine:
                def configure(self, **kwargs):
                    called.update(kwargs)

            st.engine = FakeEngine()
            st.reload_config()
            self.assertEqual(called["base_speaker"], "EN-Default")
            self.assertEqual(called["clone_mode"], "off")
            self.assertEqual(st.player._device_name, "Headphones")
            st.player.stop()

    def test_clause_splitting_breaks_long_first_sentence(self):
        eng = TTSEngine.__new__(TTSEngine)

        class FakeMelo:
            language = "EN"

            @staticmethod
            def split_sentences_into_pieces(text, lang, quiet=True):
                return [text]

        eng.melo_tts = FakeMelo()
        long_sent = (
            "Hello Hardik, I checked the system status across all modules, "
            "and everything is running smoothly without any errors at all."
        )
        pieces = eng.split_for_streaming(long_sent, first_clause_threshold=80)
        self.assertGreaterEqual(len(pieces), 2)
        self.assertTrue(pieces[0].endswith(","))

    def test_import_guard_serializes_transformers_concurrent_resolution(self):
        import concurrent.futures

        from gui.threads._import_guard import ensure_transformers_ready, preimport_base_ml

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(preimport_base_ml) for _ in range(4)]
            futs += [pool.submit(ensure_transformers_ready) for _ in range(4)]
            for fut in futs:
                fut.result()


if __name__ == "__main__":
    unittest.main()
