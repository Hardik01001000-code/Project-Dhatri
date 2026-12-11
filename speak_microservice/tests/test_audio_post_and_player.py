from contextlib import contextmanager
import sys
import time
import unittest
from types import SimpleNamespace

import numpy as np

from speak_microservice.audio_post import (
    GaplessAudioPlayer,
    postprocess_audio,
    resolve_output_device,
)


@contextmanager
def _mock_sounddevice(fake_sd):
    sentinel = object()
    prev = sys.modules.get("sounddevice", sentinel)
    sys.modules["sounddevice"] = fake_sd
    try:
        yield
    finally:
        if prev is sentinel:
            sys.modules.pop("sounddevice", None)
        else:
            sys.modules["sounddevice"] = prev


class _FakeStream:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.active = True
        self.written = []
        self.aborted = False
        self.closed = False

    def start(self):
        self.active = True

    def write(self, data):
        time.sleep(0.01)
        self.written.append(data.copy())

    def abort(self):
        self.aborted = True
        self.active = False

    def stop(self):
        self.active = False

    def close(self):
        self.closed = True


class TestAudioPostAndPlayer(unittest.TestCase):
    def test_postprocess_removes_dc_nans_trims_silence_and_limits_peaks(self):
        sr = 16000
        silence = np.zeros(int(sr * 0.25), dtype=np.float32)
        t = np.linspace(0, 0.2, int(sr * 0.2), endpoint=False, dtype=np.float32)
        tone = 0.98 * np.sin(2 * np.pi * 220 * t) + 0.15
        tone[10] = np.nan
        raw = np.concatenate([silence, tone, silence])

        out = postprocess_audio(raw, sr)
        self.assertFalse(np.isnan(out).any())
        self.assertLess(len(out), len(raw))
        self.assertLessEqual(float(np.max(np.abs(out))), 0.97)
        self.assertAlmostEqual(float(np.mean(out)), 0.0, places=2)
        self.assertLess(abs(float(out[0])), 0.02)
        self.assertLess(abs(float(out[-1])), 0.02)

    def test_resolve_output_device_prefers_name_and_host_api(self):
        fake_sd = SimpleNamespace(
            query_devices=lambda: [
                {"name": "Speakers (Realtek)", "max_output_channels": 2, "hostapi": 0},
                {"name": "Headphones (USB)", "max_output_channels": 2, "hostapi": 1},
            ]
        )
        idx = resolve_output_device(
            fake_sd, device_index=0, device_name="Headphones (USB)", host_api=1
        )
        self.assertEqual(idx, 1)

    def test_gapless_player_drops_stale_generation_on_interrupt(self):
        created_streams = []

        def _make_stream(**kwargs):
            st = _FakeStream(**kwargs)
            created_streams.append(st)
            return st

        fake_sd = SimpleNamespace(
            OutputStream=_make_stream,
            query_devices=lambda: [],
            stop=lambda: None,
        )

        with _mock_sounddevice(fake_sd):
            player = GaplessAudioPlayer(maxsize=8)
            player.start()
            gen0 = player.generation
            chunk = np.ones(4000, dtype=np.float32) * 0.2
            self.assertTrue(player.enqueue(16000, chunk, gen0))

            gen1 = player.interrupt()
            self.assertGreater(gen1, gen0)
            self.assertFalse(player.enqueue(16000, chunk, gen0))

            self.assertTrue(player.enqueue(16000, chunk, gen1))
            self.assertTrue(player.wait_until_idle(timeout=2.0))
            player.stop()

        self.assertTrue(len(created_streams) >= 1)
        self.assertTrue(any(len(st.written) > 0 for st in created_streams))

    def test_gapless_player_resamples_and_falls_back_to_stereo_48k_wasapi(self):
        created_streams = []

        def _make_wasapi_only_stream(**kwargs):
            if kwargs.get("samplerate") != 48000 or kwargs.get("channels") != 2:
                raise RuntimeError("Invalid sample rate [PaErrorCode -9997]")
            st = _FakeStream(**kwargs)
            created_streams.append(st)
            return st

        def _fake_query_devices(*args, **kwargs):
            if args:
                return {"default_samplerate": 48000.0, "max_output_channels": 2}
            return [{"name": "Speakers (WASAPI)", "max_output_channels": 2, "hostapi": 2}]

        fake_sd = SimpleNamespace(
            OutputStream=_make_wasapi_only_stream,
            query_devices=_fake_query_devices,
            stop=lambda: None,
        )

        with _mock_sounddevice(fake_sd):
            player = GaplessAudioPlayer(device_index=0, maxsize=8)
            player.start()
            try:
                chunk = np.ones(4410, dtype=np.float32) * 0.25
                self.assertTrue(player.enqueue(44100, chunk, player.generation))
                self.assertTrue(player.wait_until_idle(timeout=10.0))
            finally:
                player.stop()

        self.assertEqual(len(created_streams), 1)
        written_frames = np.concatenate(created_streams[0].written, axis=0)
        self.assertEqual(written_frames.shape[1], 2)
        self.assertGreater(written_frames.shape[0], 4500)


if __name__ == "__main__":
    unittest.main()
