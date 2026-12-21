"""Resilient webcam capture manager with MSMF-first auto backend and FPS telemetry."""

from __future__ import annotations

import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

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


def _decode_fourcc(raw_val: Any) -> str:
    try:
        code = int(raw_val or 0)
    except Exception:
        return ""
    chars = []
    for i in range(4):
        ch = (code >> (8 * i)) & 0xFF
        if 32 <= ch <= 126:
            chars.append(chr(ch))
    return "".join(chars)


class CameraManager:
    """Manages webcam opening, MSMF/DSHOW negotiation, FPS tracking, and recovery."""

    def __init__(
        self,
        camera_index: int = 0,
        target_width: int = 1280,
        target_height: int = 720,
        target_fps: int = 30,
        backend: str = "auto",
        prefer_mjpg: Optional[bool] = None,
        autofocus: bool = True,
        max_consecutive_failures: int = 15,
        max_reconnect_attempts: int = 5,
        status_callback: Optional[Callable[[str, str], None]] = None,
        capture_factory: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.camera_index = int(camera_index)
        self.target_width = max(320, int(target_width))
        self.target_height = max(240, int(target_height))
        self.target_fps = max(10, int(target_fps))
        self.backend = str(backend or "auto").strip().lower()
        self._prefer_mjpg_override = prefer_mjpg
        self.prefer_mjpg = bool(prefer_mjpg) if prefer_mjpg is not None else False
        self.autofocus = bool(autofocus)
        self.max_consecutive_failures = max(3, int(max_consecutive_failures))
        self.max_reconnect_attempts = max(1, int(max_reconnect_attempts))
        self._status_callback = status_callback
        self._capture_factory = capture_factory or cv2.VideoCapture

        self._cap: Any = None
        self._consecutive_failures = 0
        self.reconnect_count = 0
        self.actual_resolution: Tuple[int, int] = (0, 0)
        self.active_backend: str = "none"
        self.actual_fourcc: str = ""
        self.reported_fps: float = 0.0
        self.capture_fps: float = 0.0
        self.frame_seq: int = 0
        self._last_frame_ts: float = 0.0
        self._fps_window_start: float = 0.0
        self._fps_window_frames: int = 0
        self._low_fps_checked: bool = False

    def _emit_status(self, state: str, message: str = "") -> None:
        if self._status_callback:
            try:
                self._status_callback(state, message)
            except Exception:
                pass

    def _candidate_backends(self) -> List[Tuple[str, Optional[int]]]:
        if os.name != "nt":
            return [("default", None)]
        pref = self.backend
        if pref == "msmf":
            return [("msmf", cv2.CAP_MSMF)]
        if pref == "dshow":
            return [("dshow", cv2.CAP_DSHOW)]
        # On Windows integrated UVC webcams, MSMF opens ~12x faster and avoids YUY2 9 FPS caps.
        return [("msmf", cv2.CAP_MSMF), ("msmf", cv2.CAP_MSMF), ("dshow", cv2.CAP_DSHOW), ("default", None)]

    def _should_use_mjpg(self, backend_name: str) -> bool:
        if self._prefer_mjpg_override is not None:
            return bool(self._prefer_mjpg_override)
        # MSMF handles native NV12/RGB streaming cleanly; forcing MJPG can fail initStream.
        return backend_name == "dshow"

    def _open_once(self) -> Tuple[Any, str]:
        candidates = self._candidate_backends()
        for idx, (bname, api_pref) in enumerate(candidates):
            if idx > 0 and bname == "msmf":
                time.sleep(0.3)
            cap = None
            try:
                cap = (
                    self._capture_factory(self.camera_index, api_pref)
                    if api_pref is not None
                    else self._capture_factory(self.camera_index)
                )
                if cap is not None and cap.isOpened():
                    return cap, bname
                if cap is not None:
                    cap.release()
            except Exception:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
        return None, "none"

    def _apply_capture_hints(self, cap: Any, backend_name: str) -> None:
        use_mjpg = self._should_use_mjpg(backend_name)
        self.prefer_mjpg = use_mjpg
        if use_mjpg:
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            except Exception:
                pass
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)
        except Exception:
            pass
        for prop, val in (
            (cv2.CAP_PROP_FPS, self.target_fps),
            (cv2.CAP_PROP_BUFFERSIZE, 1),
            (cv2.CAP_PROP_AUTOFOCUS, 1 if self.autofocus else 0),
        ):
            try:
                cap.set(prop, val)
            except Exception:
                pass

    def open(self) -> bool:
        """Open camera stream using best available backend and apply low-latency hints."""
        self.close()
        cap, bname = self._open_once()
        if cap is None:
            self._emit_status(
                "CAMERA_ERROR",
                f"Could not open webcam device {self.camera_index}.",
            )
            return False

        self._apply_capture_hints(cap, bname)
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        self.actual_resolution = (actual_w, actual_h)
        self.active_backend = bname
        self.reported_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.actual_fourcc = _decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC))
        self._cap = cap
        self._consecutive_failures = 0
        self._last_frame_ts = 0.0
        self._fps_window_start = 0.0
        self._fps_window_frames = 0
        self.capture_fps = 0.0
        self.frame_seq = 0
        self._low_fps_checked = False
        fps_note = f" @ {self.reported_fps:.0f} FPS" if self.reported_fps > 0 else ""
        self._emit_status(
            "ONLINE",
            f"Camera {self.camera_index} opened via {bname.upper()} ({actual_w}x{actual_h}{fps_note}).",
        )
        return True

    def read_frame_packet(self) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Read one aspect-preserved frame with sequence, timestamp, and capture FPS."""
        ok, frame = self.read_frame()
        if not ok or frame is None:
            return False, None
        return True, {
            "frame": frame,
            "seq": self.frame_seq,
            "timestamp": self._last_frame_ts,
            "capture_fps": self.capture_fps,
            "backend": self.active_backend,
            "fourcc": self.actual_fourcc,
            "resolution": self.actual_resolution,
        }

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read one aspect-preserved frame; returns (ok, frame)."""
        if self._cap is None or not self._cap.isOpened():
            return False, None

        ret, frame = self._cap.read()
        if not ret or frame is None or frame.size == 0:
            self._consecutive_failures += 1
            return False, None

        now = time.perf_counter()
        if self._fps_window_start <= 0.0:
            self._fps_window_start = now
            self._fps_window_frames = 0
        else:
            self._fps_window_frames += 1
            win_dt = now - self._fps_window_start
            if win_dt >= 0.5:
                self.capture_fps = self._fps_window_frames / win_dt
                self._fps_window_start = now
                self._fps_window_frames = 0
        self._last_frame_ts = now
        self.frame_seq += 1
        self._consecutive_failures = 0

        if (
            not self._low_fps_checked
            and self.frame_seq >= 25
            and self.backend == "auto"
            and self.active_backend == "msmf"
        ):
            self._low_fps_checked = True
            if 0.0 < self.capture_fps < 12.0:
                print(
                    f"[Dhatri Vision] Warning: MSMF delivering {self.capture_fps:.1f} FPS; "
                    "consider switching camera_backend to 'dshow' in Settings."
                )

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
        for _ in range(self.max_reconnect_attempts):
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
        self.active_backend = "none"
