import threading
import unittest
from unittest.mock import patch

import numpy as np

from listen_microservice.stream_manager import (
    StreamManager,
    is_virtual_device,
    resolve_input_device,
)


class _FakeStream:
    def __init__(self, chunks=None, fail_reads=0, active=True):
        self._chunks = list(chunks or [])
        self._fail_reads = fail_reads
        self._active = active
        self.closed = False
        self.stopped = False

    def is_active(self):
        return self._active

    def get_read_available(self):
        return 1280 if self._chunks else 0

    def read(self, n, exception_on_overflow=False):
        if self._fail_reads > 0:
            self._fail_reads -= 1
            raise IOError("Device disconnected")
        if self._chunks:
            return self._chunks.pop(0)
        return np.random.randint(-200, 200, n, dtype=np.int16).tobytes()

    def stop_stream(self):
        self.stopped = True

    def start_stream(self):
        self.stopped = False

    def close(self):
        self.closed = True


class _FakePyAudio:
    def __init__(self, devices, default_idx=1, stream_factory=None):
        self._devices = devices
        self._default_idx = default_idx
        self._stream_factory = stream_factory or (lambda idx: _FakeStream())
        self.terminated = False

    def get_device_count(self):
        return len(self._devices)

    def get_device_info_by_index(self, idx):
        return self._devices[idx]

    def get_default_input_device_info(self):
        return self._devices[self._default_idx]

    def open(self, **kwargs):
        idx = kwargs.get("input_device_index", self._default_idx)
        return self._stream_factory(idx)

    def terminate(self):
        self.terminated = True


class TestStreamManager(unittest.TestCase):
    def _sample_devices(self):
        return [
            {"index": 0, "name": "Microsoft Sound Mapper - Input", "hostApi": 0, "maxInputChannels": 2},
            {"index": 1, "name": "Microphone Array (Realtek(R) Au", "hostApi": 0, "maxInputChannels": 2},
            {"index": 2, "name": "CABLE Output (VB-Audio Virtual ", "hostApi": 0, "maxInputChannels": 2},
            {"index": 3, "name": "Microphone (WO Mic Device)", "hostApi": 0, "maxInputChannels": 1},
        ]

    def test_virtual_device_detection(self):
        self.assertTrue(is_virtual_device("CABLE Output (VB-Audio Virtual "))
        self.assertTrue(is_virtual_device("Microphone (WO Mic Device)"))
        self.assertFalse(is_virtual_device("Microphone Array (Realtek(R) Au"))

    def test_rejects_legacy_virtual_cable_index_and_selects_realtek(self):
        pa = _FakePyAudio(self._sample_devices(), default_idx=1)
        idx, name, host_api, warn = resolve_input_device(pa, requested_index=2)
        self.assertEqual(idx, 1)
        self.assertIn("Realtek", name)
        self.assertEqual(host_api, 0)
        self.assertIsNotNone(warn)
        self.assertIn("CABLE Output", warn)

    def test_resolves_device_by_name_after_index_shift(self):
        shifted = [
            {"index": 0, "name": "Microsoft Sound Mapper - Input", "hostApi": 0, "maxInputChannels": 2},
            {"index": 1, "name": "CABLE Output (VB-Audio Virtual ", "hostApi": 0, "maxInputChannels": 2},
            {"index": 2, "name": "USB Headset Mic", "hostApi": 0, "maxInputChannels": 1},
            {"index": 4, "name": "Microphone Array (Realtek(R) Au", "hostApi": 0, "maxInputChannels": 2},
        ]
        # Map list indexing to device index
        pa = _FakePyAudio({d["index"]: d for d in shifted}, default_idx=2)
        pa.get_device_count = lambda: 5
        idx, name, host_api, warn = resolve_input_device(
            pa,
            requested_index=1,
            requested_name="Microphone Array (Realtek(R) Audio)",
            requested_host_api=0,
        )
        self.assertEqual(idx, 4)
        self.assertIn("Realtek", name)
        self.assertIsNone(warn)

    def test_flatline_stream_falls_back_to_hardware_mic(self):
        zero_chunk = np.zeros(1280, dtype=np.int16).tobytes()
        devices = self._sample_devices()

        def factory(idx):
            if idx == 2:
                return _FakeStream(chunks=[zero_chunk] * 5)
            return _FakeStream()

        pa = _FakePyAudio(devices, default_idx=2, stream_factory=factory)
        events = []
        mgr = StreamManager(
            requested_index=2,
            allow_virtual=True,  # Force opening idx 2 first to test flatline probe
            event_callback=lambda t, v: events.append((t, v)),
            pyaudio_factory=lambda: pa,
        )
        # Override allow_virtual during fallback probe check? If allow_virtual=True, fallback is skipped.
        # Test with non-virtual device returning flatline instead:
        devices[0] = {"index": 0, "name": "Dead USB Mic", "hostApi": 0, "maxInputChannels": 1}
        mgr = StreamManager(
            requested_index=0,
            event_callback=lambda t, v: events.append((t, v)),
            pyaudio_factory=lambda: _FakePyAudio(
                devices,
                default_idx=0,
                stream_factory=lambda i: _FakeStream(chunks=[zero_chunk] * 5) if i == 0 else _FakeStream(),
            ),
        )
        self.assertTrue(mgr.open_stream())
        self.assertEqual(mgr.active_index, 1)
        self.assertTrue(any(t == "WARN" and "flatline" in v.lower() for t, v in events))
        mgr.close()

    def test_ioerror_triggers_reconnect_and_max_attempts_emits_mic_error(self):
        events = []
        devices = self._sample_devices()
        call_count = {"n": 0}

        def pa_factory():
            call_count["n"] += 1
            if call_count["n"] == 1:
                return _FakePyAudio(
                    devices,
                    default_idx=1,
                    stream_factory=lambda i: _FakeStream(fail_reads=10),
                )
            raise OSError("Hardware gone")

        mgr = StreamManager(
            max_reconnect_attempts=2,
            shutdown_event=threading.Event(),
            event_callback=lambda t, v: events.append((t, v)),
            pyaudio_factory=pa_factory,
        )
        with patch("listen_microservice.stream_manager.time.sleep", return_value=None):
            self.assertTrue(mgr.open_stream())
            chunk = mgr.read_chunk(1280)
        self.assertIsNone(chunk)
        self.assertIn(("STATE", "RECOVERING"), events)
        self.assertIn(("STATE", "MIC_ERROR"), events)
        mgr.close()


if __name__ == "__main__":
    unittest.main()
