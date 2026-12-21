"""Video capture/display QThread with single-slot drop-stale frame coalescing."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional

from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtGui import QImage

from config_manager import config


class VideoThread(QThread):
    """Bridges vision_microservice display packets to PyQt6 without UI queue buildup."""

    frame_ready = pyqtSignal()
    change_pixmap_signal = pyqtSignal(QImage)
    status_signal = pyqtSignal(str, str)
    error_signal = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self._run_flag = True
        self._mailbox_lock = threading.Lock()
        self._latest_packet: Optional[Dict[str, Any]] = None
        self._display_fps: float = 0.0
        self._fps_window_start: float = 0.0
        self._fps_window_frames: int = 0
        self._display_enhance: str = str(config.get("vision", "display_enhance", "none"))

    def set_display_enhance(self, mode: str) -> None:
        self._display_enhance = str(mode or "none").strip().lower()

    def consume_latest_packet(self) -> Optional[Dict[str, Any]]:
        """Pop the newest packet (dropping any stale intermediate frames cleanly)."""
        with self._mailbox_lock:
            pkt = self._latest_packet
            self._latest_packet = None
            return pkt

    @property
    def display_fps(self) -> float:
        return self._display_fps

    def _record_display_fps(self, vms: Any) -> float:
        now = time.perf_counter()
        if self._fps_window_start <= 0.0:
            self._fps_window_start = now
            self._fps_window_frames = 0
        else:
            self._fps_window_frames += 1
            win_dt = now - self._fps_window_start
            if win_dt >= 0.5:
                self._display_fps = self._fps_window_frames / win_dt
                self._fps_window_start = now
                self._fps_window_frames = 0
        if hasattr(vms, "report_display_fps"):
            vms.report_display_fps(self._display_fps)
        return self._display_fps

    def run(self) -> None:
        try:
            from vision_microservice import main_vision_service as vms
        except ImportError as exc:
            err = f"Error importing vision microservice: {exc}"
            print(f"[Dhatri Vision] {err}")
            self.error_signal.emit(err)
            return

        def _on_status(state: str, message: str) -> None:
            self.status_signal.emit(state, message)
            if state in ("CAMERA_ERROR", "MODEL_ERROR") and message:
                self.error_signal.emit(message)

        vms.register_status_callback(_on_status)
        try:
            print("[Dhatri Vision] Connecting to Vision Microservice...", flush=True)
            vms.start_workers()
            print("[Dhatri Vision] Subscribed to vision data stream.", flush=True)

            while self._run_flag:
                if vms.shutdown_event.is_set():
                    break

                packet = vms.get_display_packet(timeout=0.08)
                if packet is None:
                    continue

                frame = packet["frame"]
                mode = self._display_enhance
                if mode != "none" and hasattr(vms, "apply_display_enhancement"):
                    frame = vms.apply_display_enhancement(frame, mode)
                    packet["frame"] = frame

                disp_fps = self._record_display_fps(vms)
                packet["display_fps"] = disp_fps

                with self._mailbox_lock:
                    already_pending = self._latest_packet is not None
                    self._latest_packet = packet

                # Only emit wake signal if no stale wakeup is already queued on the UI thread
                if not already_pending:
                    self.frame_ready.emit()

                # Legacy signal fallback for any external QImage listener
                if self.receivers(self.change_pixmap_signal) > 0:
                    h, w, ch = frame.shape
                    qimg = QImage(
                        frame.data, w, h, ch * w, QImage.Format.Format_BGR888
                    ).copy()
                    self.change_pixmap_signal.emit(qimg)
        finally:
            vms.unregister_status_callback(_on_status)
            print("[Dhatri Vision] Stopping microservice threads...", flush=True)
            vms.stop_workers()
            print("[Dhatri Vision] Camera released by microservice.", flush=True)

    def stop(self) -> None:
        self._run_flag = False
        self.wait(4000)
