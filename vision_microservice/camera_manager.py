"""Resilient webcam capture manager with aspect-ratio preservation and reconnect."""

from __future__ import annotations

import os
import time
from typing import Any, Callable, Optional, Tuple

import cv2
import numpy as np


def resize_preserving_aspect(
    frame: np.ndarray,
    max_width: int = 1280,
    max_height: int = 720,
) -> np.ndarray:
    """Downscale frame proportionally only if it exceeds max bounds; never squash."""
    if frame is None or frame.size == 0:
        return frame
    height, width = frame.shape[:2]
    if width <= max_width and height <= max_height:
        return frame
    scale = min(max_width / float(width), max_height / float(height))
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


class CameraManager:
    """Manages webcam opening, MJPG low-latency config, health checks, and recovery."""

    def __init__(
        self,
        camera_index: int = 0,
        target_width: int = 1280,
        target_height: int = 720,
        prefer_mjpg: bool = True,
        max_consecutive_failures: int = 15,
        max_reconnect_attempts: int = 5,
        status_callback: Optional[Callable[[str, str], None]] = None,
        capture_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.camera_index = int(camera_index)
        self.target_width = max(320, int(target_width))
        self.target_height = max(240, int(target_height))
        self.prefer_mjpg = bool(prefer_mjpg)
        self.max_consecutive_failures = max(3, int(max_consecutive_failures))
        self.max_reconnect_attempts = max(1, int(max_reconnect_attempts))
        self._status_callback = status_callback
        self._capture_factory = capture_factory or cv2.VideoCapture

        self._cap: Any = None
        self._consecutive_failures = 0
        self.reconnect_count = 0
        self.actual_resolution: Tuple[int, int] = (0, 0)

    def _emit_status(self, state: str, message: str = "") -> None:
        if self._status_callback:
            try:
                self._status_callback(state, message)
            except Exception:
                pass

    def _open_once(self) -> Any:
        cap = None
        if os.name == "nt":
            try:
                cap = self._capture_factory(self.camera_index, cv2.CAP_DSHOW)
                if cap is not None and cap.isOpened():
                    return cap
                if cap is not None:
                    cap.release()
            except Exception:
                pass

        cap = self._capture_factory(self.camera_index)
        if cap is not None and cap.isOpened():
            return cap
        if cap is not None:
            cap.release()
        return None

    def open(self) -> bool:
        """Open camera stream and apply MJPG + low-buffer resolution hints."""
        self.close()
        cap = self._open_once()
        if cap is None:
            self._emit_status(
                "CAMERA_ERROR",
                f"Could not open webcam device {self.camera_index}.",
            )
            return False

        if self.prefer_mjpg:
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            except Exception:
                pass
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        self.actual_resolution = (actual_w, actual_h)
        self._cap = cap
        self._consecutive_failures = 0
        self._emit_status(
            "ONLINE",
            f"Camera {self.camera_index} opened ({actual_w}x{actual_h}).",
        )
        return True

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read one aspect-preserved frame; returns (ok, frame)."""
        if self._cap is None or not self._cap.isOpened():
            return False, None

        ret, frame = self._cap.read()
        if not ret or frame is None or frame.size == 0:
            self._consecutive_failures += 1
            return False, None

        self._consecutive_failures = 0
        frame = resize_preserving_aspect(
            frame, max_width=self.target_width, max_height=self.target_height
        )
        h, w = frame.shape[:2]
        self.actual_resolution = (w, h)
        return True, frame

    def needs_reconnect(self) -> bool:
        return (
            self._cap is None
            or not self._cap.isOpened()
            or self._consecutive_failures >= self.max_consecutive_failures
        )

    def reconnect(self, shutdown_event: Any = None) -> bool:
        """Attempt exponential-backoff recovery of the webcam stream."""
        self._emit_status(
            "RECOVERING",
            f"Camera {self.camera_index} signal lost; attempting reconnect...",
        )
        delay = 0.5
        for attempt in range(1, self.max_reconnect_attempts + 1):
            if shutdown_event is not None and shutdown_event.is_set():
                return False
            self.close()
            if shutdown_event is not None:
                if shutdown_event.wait(delay):
                    return False
            else:
                time.sleep(delay)
            if self.open():
                self.reconnect_count += 1
                return True
            delay = min(4.0, delay * 2.0)

        self._emit_status(
            "CAMERA_ERROR",
            f"Camera {self.camera_index} failed after {self.max_reconnect_attempts} reconnect attempts.",
        )
        return False

    def close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
