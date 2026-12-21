import threading
import unittest

import cv2
import numpy as np

from vision_microservice.camera_manager import CameraManager, resize_preserving_aspect


class _FakeCap:
    def __init__(self, frames, width=1280, height=720, opened=True):
        self._frames = list(frames)
        self._idx = 0
        self._width = width
        self._height = height
        self._opened = opened

    def isOpened(self):
        return self._opened

    def set(self, prop, val):
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            self._width = int(val)
        elif prop == cv2.CAP_PROP_FRAME_HEIGHT:
            self._height = int(val)

    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._width)
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._height)
        return 0.0

    def read(self):
        if not self._opened or self._idx >= len(self._frames):
            return False, None
        item = self._frames[self._idx]
        self._idx += 1
        if item is None:
            return False, None
        return True, item

    def release(self):
        self._opened = False


class TestCameraManager(unittest.TestCase):
    def test_resize_preserving_aspect_keeps_16_9_and_scales_1080p(self):
        frame_720 = np.zeros((720, 1280, 3), dtype=np.uint8)
        out_720 = resize_preserving_aspect(frame_720, 1280, 720)
        self.assertEqual(out_720.shape[:2], (720, 1280))

        frame_1080 = np.zeros((1080, 1920, 3), dtype=np.uint8)
        out_1080 = resize_preserving_aspect(frame_1080, 1280, 720)
        self.assertEqual(out_1080.shape[:2], (720, 1280))

        frame_480 = np.zeros((480, 640, 3), dtype=np.uint8)
        out_480 = resize_preserving_aspect(frame_480, 1280, 720)
        self.assertEqual(out_480.shape[:2], (480, 640))

    def test_open_failure_emits_camera_error(self):
        events = []
        mgr = CameraManager(
            camera_index=9,
            status_callback=lambda st, msg: events.append((st, msg)),
            capture_factory=lambda *a: _FakeCap([], opened=False),
        )
        self.assertFalse(mgr.open())
        self.assertEqual(events[-1][0], "CAMERA_ERROR")

    def test_reconnect_recovers_after_frame_failures(self):
        good = np.zeros((720, 1280, 3), dtype=np.uint8)
        caps = [
            _FakeCap([None, None, None], opened=True),
            _FakeCap([good], opened=True),
        ]
        idx = {"n": 0}

        def _factory(*_args):
            c = caps[min(idx["n"], len(caps) - 1)]
            idx["n"] += 1
            return c

        events = []
        mgr = CameraManager(
            camera_index=0,
            max_consecutive_failures=3,
            max_reconnect_attempts=2,
            status_callback=lambda st, msg: events.append(st),
            capture_factory=_factory,
        )
        self.assertTrue(mgr.open())
        for _ in range(3):
            ok, _ = mgr.read_frame()
            self.assertFalse(ok)
        self.assertTrue(mgr.needs_reconnect())
        self.assertTrue(mgr.reconnect(shutdown_event=threading.Event()))
        self.assertEqual(mgr.reconnect_count, 1)
        ok, frame = mgr.read_frame()
        self.assertTrue(ok)
        self.assertEqual(frame.shape[:2], (720, 1280))
        self.assertIn("RECOVERING", events)
        self.assertEqual(events[-1], "ONLINE")

    def test_backend_order_and_packet_metadata(self):
        import os

        seen = []
        good = np.zeros((720, 1280, 3), dtype=np.uint8)

        def _factory(idx, api=None):
            seen.append(api)
            return _FakeCap([good, good], opened=True)

        mgr = CameraManager(camera_index=0, backend="auto", capture_factory=_factory)
        self.assertTrue(mgr.open())
        if os.name == "nt":
            self.assertEqual(seen[0], cv2.CAP_MSMF)
            self.assertEqual(mgr.active_backend, "msmf")
            self.assertFalse(mgr.prefer_mjpg)

        ok, pkt = mgr.read_frame_packet()
        self.assertTrue(ok)
        self.assertIsNotNone(pkt)
        self.assertEqual(pkt["seq"], 1)
        self.assertEqual(pkt["resolution"], (1280, 720))

        # Explicit DSHOW chooses DSHOW + MJPG
        seen.clear()
        mgr_d = CameraManager(camera_index=0, backend="dshow", capture_factory=_factory)
        self.assertTrue(mgr_d.open())
        if os.name == "nt":
            self.assertEqual(seen[0], cv2.CAP_DSHOW)
            self.assertEqual(mgr_d.active_backend, "dshow")
            self.assertTrue(mgr_d.prefer_mjpg)


if __name__ == "__main__":
    unittest.main()
