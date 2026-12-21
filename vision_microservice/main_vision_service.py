# -*- coding: utf-8 -*-
"""Dhatri Vision Microservice orchestrating CameraManager, YOLO26/YOLOE-26, and ArcFace."""

from __future__ import annotations

import asyncio
import json
import os
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

# ── Ultralytics Telemetry Suppression ────────────────────────────────────────
os.environ["YOLO_VERBOSE"] = "False"
os.environ["YOLO_SYNC"] = "False"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from ultralytics import settings

try:
    settings.update({"sync": False})
except Exception:
    pass

import cv2
import numpy as np
import uvicorn
from fastapi import Body, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from vision_microservice.camera_manager import CameraManager
from vision_microservice.face_engine import FaceEngine, FaceInspectionResult
from vision_microservice.object_engine import (
    DEFAULT_OPEN_VOCAB_CLASSES,
    ObjectDetection,
    ObjectDetector,
    is_yoloe_model,
    preprocess_for_inference,
    sanitize_open_vocab_classes,
)


def detect_gpu_capabilities() -> Dict[str, Any]:
    """Probe PyTorch CUDA and ONNXRuntime capabilities cleanly."""
    result: Dict[str, Any] = {
        "yolo_device": "cpu",
        "face_model": "scrfd+arcface_cpu",
        "torch_cuda": False,
        "dlib_cuda": False,
        "gpu_name": None,
        "gpu_vram_mb": None,
    }

    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            torch.tensor([1.0]).cuda()
            props = torch.cuda.get_device_properties(0)
            result["torch_cuda"] = True
            result["yolo_device"] = 0
            result["gpu_name"] = torch.cuda.get_device_name(0)
            result["gpu_vram_mb"] = int(props.total_memory / (1024 * 1024))
    except Exception:
        pass

    return result


def print_gpu_diagnostics(gpu_info: Dict[str, Any]) -> None:
    """Print startup hardware diagnostics banner with ASCII fallback."""
    try:
        divider = "=" * 62
        print(f"\n+{divider}+")
        print(f"|  [*] DHATRI VISION -- HARDWARE DIAGNOSTICS{' ' * 19}|")
        print(f"+{divider}+")
        if gpu_info["gpu_name"]:
            name = str(gpu_info["gpu_name"])
            vram = gpu_info["gpu_vram_mb"]
            print(f"|  GPU Found  : {name:<47}|")
            print(f"|  VRAM       : {str(vram) + ' MB':<47}|")
        else:
            print(f"|  GPU Found  : {'None detected':<47}|")
        print(f"+{divider}+")
        yolo_status = (
            "[OK] NVIDIA GPU (PyTorch CUDA FP16)"
            if gpu_info["torch_cuda"]
            else "[--] CPU only (PyTorch CUDA unavailable)"
        )
        print(f"|  Object Det : {yolo_status:<47}|")
        print(f"|  Face Recog : {'[OK] SCRFD + LVFace-B / AdaFace / ArcFace (ONNX)':<47}|")
        print(f"+{divider}+\n")
    except (UnicodeEncodeError, UnicodeDecodeError):
        print(
            f"[Dhatri Vision] GPU={gpu_info.get('gpu_name')} "
            f"VRAM={gpu_info.get('gpu_vram_mb')}MB CUDA={gpu_info.get('torch_cuda')}"
        )


GPU_INFO = detect_gpu_capabilities()
print_gpu_diagnostics(GPU_INFO)
SAFE_DEVICE = GPU_INFO["yolo_device"]
FACE_DETECT_MODEL = GPU_INFO["face_model"]

# =============================================================================
#  CONFIGURATION & DIRECTORIES
# =============================================================================

MODELS_DIR = os.path.join(BASE_DIR, "models")
UNKNOWN_FACES_DIR = os.path.join(BASE_DIR, "unknown_faces")
KNOWN_FACES_DIR = os.path.join(BASE_DIR, "known_faces")
VISION_DB_PATH = os.path.join(BASE_DIR, "vision_memory.db")

INFERENCE_EVERY_N_FRAMES = 4
FACE_MATCH_TOLERANCE = 0.6  # Legacy compatibility constant

ACTIVE_VISION_CONFIG: Dict[str, Any] = {
    "camera_index": 0,
    "camera_backend": "auto",
    "capture_width": 1280,
    "capture_height": 720,
    "display_width": 1280,
    "display_height": 720,
    "target_fps": 30,
    "mirror_feed": True,
    "fit_mode": "contain",
    "display_enhance": "none",
    "overlay_style": "hud",
    "inference_frame_skip": INFERENCE_EVERY_N_FRAMES,
    "adaptive_frame_skip": True,
    "yolo_model": "yoloe-26m-seg.pt",
    "yolo_conf_threshold": 0.45,
    "yolo_imgsz": 640,
    "open_vocab_classes": list(DEFAULT_OPEN_VOCAB_CLASSES),
    "face_model": "auto",
    "secondary_face_model": "auto",
    "face_det_model": "det_10g.onnx",
    "face_execution_provider": "auto",
    "face_enable_fiqa": True,
    "face_enable_headpose": True,
    "face_enable_liveness": False,
    "face_liveness_threshold": 0.50,
    "face_live_flip_tta": False,
    "face_similarity_threshold": None,
    "face_match_tolerance": FACE_MATCH_TOLERANCE,
    "api_host": "127.0.0.1",
    "api_port": 8000,
}

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(UNKNOWN_FACES_DIR, exist_ok=True)
os.makedirs(KNOWN_FACES_DIR, exist_ok=True)

# =============================================================================
#  THREAD-SAFE GLOBAL STATE & QUEUES
# =============================================================================

_state_lock = threading.Lock()
_broadcast_seq = 0
_status_callbacks: List[Callable[[str, str], None]] = []

latest_broadcast_data: Dict[str, Any] = {
    "timestamp": 0.0,
    "status": "stopped",
    "detected_objects": [],
    "object_counts": {},
    "object_details": [],
    "recognized_faces": [],
    "face_details": [],
    "unknown_faces_count": 0,
    "scene_events": [],
    "telemetry": {},
}

_worker_diagnostics: Dict[str, Any] = {
    "status": "stopped",
    "status_message": "",
    "camera_resolution": (0, 0),
    "camera_backend": "none",
    "camera_fourcc": "",
    "capture_fps": 0.0,
    "display_fps": 0.0,
    "yolo_model": ACTIVE_VISION_CONFIG["yolo_model"],
    "yolo_device": str(SAFE_DEVICE),
    "yolo_fp16": SAFE_DEVICE != "cpu",
    "open_vocab": is_yoloe_model(ACTIVE_VISION_CONFIG["yolo_model"]),
    "open_vocab_count": len(ACTIVE_VISION_CONFIG["open_vocab_classes"]),
    "face_backend": "SCRFD-10GF + ArcFace-R50",
    "known_people_count": 0,
    "known_templates_count": 0,
    "inference_ms": 0.0,
    "object_ms": 0.0,
    "face_ms": 0.0,
    "effective_fps": 0.0,
    "vram_alloc_mb": 0.0,
}

shutdown_event = threading.Event()
display_queue: queue.Queue = queue.Queue(maxsize=1)
inference_queue: queue.Queue = queue.Queue(maxsize=1)
_raw_frame_lock = threading.Lock()
_latest_raw_frame: Optional[np.ndarray] = None

shared_annotations: Dict[str, Any] = {
    "lock": threading.Lock(),
    "boxes": [],
    "seq": 0,
}


class BoxDisplaySmoother:
    """Interpolates bounding boxes at 30 FPS between inference cycles via sparse LK flow."""

    def __init__(self, target_flow_width: int = 320, max_shift_px: float = 28.0) -> None:
        self.target_flow_width = int(target_flow_width)
        self.max_shift_px = float(max_shift_px)
        self._lock = threading.Lock()
        self._prev_gray: Optional[np.ndarray] = None
        self._active_boxes: List[Dict[str, Any]] = []
        self._last_seq: int = -1

    def reset(self) -> None:
        with self._lock:
            self._prev_gray = None
            self._active_boxes = []
            self._last_seq = -1

    @staticmethod
    def _box_iou(a: List[float], b: List[float]) -> float:
        x1 = max(a[0], b[0])
        y1 = max(a[1], b[1])
        x2 = min(a[2], b[2])
        y2 = min(a[3], b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if inter <= 0.0:
            return 0.0
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        union = area_a + area_b - inter
        return inter / union if union > 0.0 else 0.0

    @staticmethod
    def _label_prefix(label: str) -> str:
        return label.split(" (", 1)[0]

    def _blend_authoritative(self, raw_boxes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        blended: List[Dict[str, Any]] = []
        used = set()
        for raw in raw_boxes:
            rbox = [float(v) for v in raw["box"]]
            rpref = self._label_prefix(raw["label"])
            best_idx = -1
            best_iou = 0.40
            for i, prev in enumerate(self._active_boxes):
                if i in used or self._label_prefix(prev["label"]) != rpref:
                    continue
                iou = self._box_iou(prev["box"], rbox)
                if iou >= best_iou:
                    best_iou = iou
                    best_idx = i
            if best_idx >= 0:
                used.add(best_idx)
                pbox = self._active_boxes[best_idx]["box"]
                merged = [0.82 * r + 0.18 * p for r, p in zip(rbox, pbox)]
            else:
                merged = rbox
            blended.append(
                {
                    "box": merged,
                    "label": raw["label"],
                    "color": raw["color"],
                    "kind": raw.get("kind", "object"),
                }
            )
        return blended

    def _shift_with_optical_flow(
        self, prev_gray: np.ndarray, curr_gray: np.ndarray, scale: float, h: int, w: int
    ) -> None:
        if not self._active_boxes:
            return
        pts_list: List[List[float]] = []
        box_slices: List[tuple[int, int]] = []
        for item in self._active_boxes:
            x1, y1, x2, y2 = item["box"]
            sx1, sy1, sx2, sy2 = x1 * scale, y1 * scale, x2 * scale, y2 * scale
            cx, cy = 0.5 * (sx1 + sx2), 0.5 * (sy1 + sy2)
            bw, bh = max(2.0, sx2 - sx1), max(2.0, sy2 - sy1)
            start = len(pts_list)
            pts_list.extend(
                [
                    [cx, cy],
                    [cx - 0.22 * bw, cy - 0.22 * bh],
                    [cx + 0.22 * bw, cy - 0.22 * bh],
                    [cx - 0.22 * bw, cy + 0.22 * bh],
                    [cx + 0.22 * bw, cy + 0.22 * bh],
                ]
            )
            box_slices.append((start, len(pts_list)))

        pts = np.asarray(pts_list, dtype=np.float32).reshape(-1, 1, 2)
        nxt, st1, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, curr_gray, pts, None, winSize=(11, 11), maxLevel=2
        )
        back, st2, _ = cv2.calcOpticalFlowPyrLK(
            curr_gray, prev_gray, nxt, None, winSize=(11, 11), maxLevel=2
        )
        if nxt is None or back is None:
            return

        fb_err = np.linalg.norm(pts.reshape(-1, 2) - back.reshape(-1, 2), axis=1)
        deltas = (nxt.reshape(-1, 2) - pts.reshape(-1, 2)) / max(1e-6, scale)
        valid = (st1.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb_err < 2.0)

        for item, (s_idx, e_idx) in zip(self._active_boxes, box_slices):
            v_mask = valid[s_idx:e_idx]
            if int(np.sum(v_mask)) < 2:
                continue
            dxy = deltas[s_idx:e_idx][v_mask]
            dx = float(np.median(dxy[:, 0]))
            dy = float(np.median(dxy[:, 1]))
            # Scale max allowed optical-flow step with frame width so fast head turns stay locked
            eff_max_shift = max(self.max_shift_px, 0.045 * float(w))
            if abs(dx) > eff_max_shift or abs(dy) > eff_max_shift:
                continue
            if abs(dx) < 0.35 and abs(dy) < 0.35:
                continue
            x1, y1, x2, y2 = item["box"]
            bw, bh = x2 - x1, y2 - y1
            nx1 = float(np.clip(x1 + dx, 0.0, max(0.0, w - bw)))
            ny1 = float(np.clip(y1 + dy, 0.0, max(0.0, h - bh)))
            item["box"] = [nx1, ny1, nx1 + bw, ny1 + bh]

    def update(
        self, frame: np.ndarray, raw_boxes: List[Dict[str, Any]], annotation_seq: int
    ) -> List[Dict[str, Any]]:
        if frame is None or frame.size == 0:
            return raw_boxes

        h, w = frame.shape[:2]
        scale = min(1.0, self.target_flow_width / float(max(1, w)))
        sw = max(32, int(round(w * scale)))
        sh = max(24, int(round(h * scale)))

        with self._lock:
            if not raw_boxes and not self._active_boxes:
                self._prev_gray = None
                self._last_seq = annotation_seq
                return []

            # Resize BGR before grayscale conversion to avoid full-720p cvtColor 30x/sec
            small_bgr = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_NEAREST)
            curr_gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)

            if annotation_seq != self._last_seq:
                self._active_boxes = self._blend_authoritative(raw_boxes)
                self._last_seq = annotation_seq
            elif (
                self._prev_gray is not None
                and self._prev_gray.shape == curr_gray.shape
                and self._active_boxes
            ):
                self._shift_with_optical_flow(self._prev_gray, curr_gray, scale, h, w)

            self._prev_gray = curr_gray
            return [
                {
                    "box": [int(round(v)) for v in item["box"]],
                    "label": item["label"],
                    "color": item["color"],
                    "kind": item.get("kind", "object"),
                }
                for item in self._active_boxes
            ]


_box_smoother = BoxDisplaySmoother()


class SceneEventTracker:
    """Debounces arrival/departure events so Brain sees meaningful transitions."""

    def __init__(self, absent_reset_sec: float = 10.0, event_ttl_sec: float = 15.0) -> None:
        self.absent_reset_sec = float(absent_reset_sec)
        self.event_ttl_sec = float(event_ttl_sec)
        self._present: Dict[str, float] = {}
        self._last_absent: Dict[str, float] = {}
        self._last_unknown_ts: float = 0.0
        self._active_events: List[tuple[str, float]] = []

    def reset(self) -> None:
        self._present.clear()
        self._last_absent.clear()
        self._last_unknown_ts = 0.0
        self._active_events.clear()

    def update(self, recognized_faces: List[str], unknown_count: int, now: float) -> List[str]:
        current = set(recognized_faces)
        for name in current:
            if name not in self._present:
                last_left = self._last_absent.get(name, 0.0)
                if last_left == 0.0 or (now - last_left) >= self.absent_reset_sec:
                    self._active_events.append((f"{name} arrived", now))
            self._present[name] = now

        for name in list(self._present.keys()):
            if name not in current and (now - self._present[name]) >= self.absent_reset_sec:
                self._last_absent[name] = now
                self._present.pop(name, None)
                self._active_events.append((f"{name} left", now))

        if unknown_count > 0 and (now - self._last_unknown_ts) >= 15.0:
            self._last_unknown_ts = now
            self._active_events.append(("Unrecognized person visible", now))

        self._active_events = [
            (msg, ts) for msg, ts in self._active_events if (now - ts) <= self.event_ttl_sec
        ]
        # Keep unique latest order
        seen = set()
        out: List[str] = []
        for msg, _ in reversed(self._active_events):
            if msg not in seen:
                seen.add(msg)
                out.append(msg)
        return list(reversed(out))


_scene_events = SceneEventTracker()

_workers_lock = threading.Lock()
_workers: List[threading.Thread] = []
_object_detector: Optional[ObjectDetector] = None
_face_engine: Optional[FaceEngine] = None
_models_loaded = False
_models_lock = threading.Lock()


def register_status_callback(cb: Callable[[str, str], None]) -> None:
    with _state_lock:
        if cb not in _status_callbacks:
            _status_callbacks.append(cb)


def unregister_status_callback(cb: Callable[[str, str], None]) -> None:
    with _state_lock:
        if cb in _status_callbacks:
            _status_callbacks.remove(cb)


def _emit_worker_status(state: str, message: str = "") -> None:
    with _state_lock:
        _worker_diagnostics["status"] = state
        _worker_diagnostics["status_message"] = message
        latest_broadcast_data["status"] = state.lower()
        callbacks = list(_status_callbacks)
    for cb in callbacks:
        try:
            cb(state, message)
        except Exception:
            pass


def _put_latest(q: queue.Queue, item: Any) -> None:
    while True:
        try:
            q.put_nowait(item)
            return
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass


def _clear_queue(q: queue.Queue) -> None:
    while True:
        try:
            q.get_nowait()
        except queue.Empty:
            break


def _reset_runtime_outputs(status: str = "stopped") -> None:
    global _broadcast_seq
    with shared_annotations["lock"]:
        shared_annotations["boxes"] = []
        shared_annotations["seq"] = shared_annotations.get("seq", 0) + 1
    _box_smoother.reset()
    _scene_events.reset()
    with _state_lock:
        _broadcast_seq += 1
        latest_broadcast_data.clear()
        latest_broadcast_data.update(
            {
                "timestamp": 0.0,
                "status": status,
                "detected_objects": [],
                "object_counts": {},
                "object_details": [],
                "recognized_faces": [],
                "face_details": [],
                "unknown_faces_count": 0,
                "scene_events": [],
                "telemetry": {},
            }
        )
        _worker_diagnostics["status"] = status
        _worker_diagnostics["status_message"] = ""


def get_latest_broadcast_data() -> Dict[str, Any]:
    with _state_lock:
        return json.loads(json.dumps(latest_broadcast_data))


def get_vision_diagnostics() -> Dict[str, Any]:
    with _state_lock:
        diag = dict(_worker_diagnostics)
    diag["gpu_info"] = dict(GPU_INFO)
    if SAFE_DEVICE != "cpu":
        try:
            import torch

            if torch.cuda.is_available():
                diag["vram_alloc_mb"] = round(
                    torch.cuda.memory_allocated(0) / (1024 * 1024), 1
                )
        except Exception:
            pass
    return diag


def update_vision_config(
    camera_index: Optional[int] = None,
    frame_skip: Optional[int] = None,
    face_tolerance: Optional[float] = None,
    yolo_model: Optional[str] = None,
    yolo_conf_threshold: Optional[float] = None,
    yolo_imgsz: Optional[int] = None,
    open_vocab_classes: Optional[Union[str, Sequence[str]]] = None,
    face_similarity_threshold: Optional[float] = None,
    capture_width: Optional[int] = None,
    capture_height: Optional[int] = None,
    display_width: Optional[int] = None,
    display_height: Optional[int] = None,
    target_fps: Optional[int] = None,
    adaptive_frame_skip: Optional[bool] = None,
    face_model: Optional[str] = None,
    secondary_face_model: Optional[str] = None,
    face_det_model: Optional[str] = None,
    face_execution_provider: Optional[str] = None,
    face_enable_fiqa: Optional[bool] = None,
    face_enable_headpose: Optional[bool] = None,
    face_enable_liveness: Optional[bool] = None,
    face_liveness_threshold: Optional[float] = None,
    face_live_flip_tta: Optional[bool] = None,
    camera_backend: Optional[str] = None,
    mirror_feed: Optional[bool] = None,
    fit_mode: Optional[str] = None,
    display_enhance: Optional[str] = None,
    overlay_style: Optional[str] = None,
    api_host: Optional[str] = None,
    api_port: Optional[int] = None,
) -> None:
    """Dynamically update vision parameters; propagates immediately to active engines."""
    simple_updates: Dict[str, Any] = {
        "camera_index": int(camera_index) if camera_index is not None else None,
        "camera_backend": str(camera_backend) if camera_backend is not None else None,
        "mirror_feed": bool(mirror_feed) if mirror_feed is not None else None,
        "fit_mode": str(fit_mode) if fit_mode is not None else None,
        "display_enhance": str(display_enhance) if display_enhance is not None else None,
        "overlay_style": str(overlay_style) if overlay_style is not None else None,
        "inference_frame_skip": max(1, int(frame_skip)) if frame_skip is not None else None,
        "yolo_model": str(yolo_model) if yolo_model is not None else None,
        "yolo_conf_threshold": (
            float(np.clip(float(yolo_conf_threshold), 0.20, 0.90))
            if yolo_conf_threshold is not None
            else None
        ),
        "yolo_imgsz": max(320, int(yolo_imgsz)) if yolo_imgsz is not None else None,
        "open_vocab_classes": (
            sanitize_open_vocab_classes(open_vocab_classes)
            if open_vocab_classes is not None
            else None
        ),
        "capture_width": max(320, int(capture_width)) if capture_width is not None else None,
        "capture_height": max(240, int(capture_height)) if capture_height is not None else None,
        "display_width": max(320, int(display_width)) if display_width is not None else None,
        "display_height": max(240, int(display_height)) if display_height is not None else None,
        "target_fps": max(10, int(target_fps)) if target_fps is not None else None,
        "adaptive_frame_skip": bool(adaptive_frame_skip) if adaptive_frame_skip is not None else None,
        "face_model": str(face_model) if face_model is not None else None,
        "secondary_face_model": str(secondary_face_model) if secondary_face_model is not None else None,
        "face_det_model": str(face_det_model) if face_det_model is not None else None,
        "face_execution_provider": (
            str(face_execution_provider) if face_execution_provider is not None else None
        ),
        "face_enable_fiqa": bool(face_enable_fiqa) if face_enable_fiqa is not None else None,
        "face_enable_headpose": bool(face_enable_headpose) if face_enable_headpose is not None else None,
        "face_enable_liveness": bool(face_enable_liveness) if face_enable_liveness is not None else None,
        "face_liveness_threshold": (
            float(np.clip(float(face_liveness_threshold), 0.20, 0.90))
            if face_liveness_threshold is not None
            else None
        ),
        "face_live_flip_tta": bool(face_live_flip_tta) if face_live_flip_tta is not None else None,
        "face_similarity_threshold": (
            float(np.clip(float(face_similarity_threshold), 0.25, 0.70))
            if face_similarity_threshold is not None
            else None
        ),
        "face_match_tolerance": float(face_tolerance) if face_tolerance is not None else None,
        "api_host": str(api_host) if api_host is not None else None,
        "api_port": int(api_port) if api_port is not None else None,
    }
    for key, val in simple_updates.items():
        if val is not None:
            ACTIVE_VISION_CONFIG[key] = val

    if _object_detector is not None:
        _object_detector.update_config(
            conf_threshold=ACTIVE_VISION_CONFIG["yolo_conf_threshold"],
            imgsz=ACTIVE_VISION_CONFIG["yolo_imgsz"],
            open_vocab_classes=(
                ACTIVE_VISION_CONFIG["open_vocab_classes"]
                if open_vocab_classes is not None
                else None
            ),
        )
        with _state_lock:
            _worker_diagnostics["open_vocab"] = _object_detector.is_yoloe
            _worker_diagnostics["open_vocab_count"] = len(_object_detector.open_vocab_classes)
    if _face_engine is not None:
        _face_engine.update_config(
            similarity_threshold=(
                ACTIVE_VISION_CONFIG["face_similarity_threshold"]
                if face_similarity_threshold is not None
                else None
            ),
            legacy_tolerance=(
                float(face_tolerance)
                if (face_similarity_threshold is None and face_tolerance is not None)
                else None
            ),
            enable_liveness=face_enable_liveness,
            liveness_threshold=face_liveness_threshold,
            live_flip_tta=face_live_flip_tta,
        )


def _build_face_engine() -> FaceEngine:
    fe = FaceEngine(
        models_dir=MODELS_DIR,
        known_faces_dir=KNOWN_FACES_DIR,
        unknown_faces_dir=UNKNOWN_FACES_DIR,
        db_path=VISION_DB_PATH,
        similarity_threshold=ACTIVE_VISION_CONFIG.get("face_similarity_threshold"),
        face_model=ACTIVE_VISION_CONFIG.get("face_model", "auto"),
        secondary_face_model=ACTIVE_VISION_CONFIG.get("secondary_face_model", "auto"),
        det_model=ACTIVE_VISION_CONFIG.get("face_det_model", "det_10g.onnx"),
        execution_provider=ACTIVE_VISION_CONFIG.get("face_execution_provider", "auto"),
        enable_fiqa=bool(ACTIVE_VISION_CONFIG.get("face_enable_fiqa", True)),
        enable_headpose=bool(ACTIVE_VISION_CONFIG.get("face_enable_headpose", True)),
        enable_liveness=bool(ACTIVE_VISION_CONFIG.get("face_enable_liveness", False)),
        liveness_threshold=float(ACTIVE_VISION_CONFIG.get("face_liveness_threshold", 0.50)),
        live_flip_tta=bool(ACTIVE_VISION_CONFIG.get("face_live_flip_tta", False)),
    )
    fe.load()
    return fe


def load_models(force_reload_yolo: bool = False, force_reload_face: bool = False) -> bool:
    """Load YOLO26/YOLOE-26 object detector and pluggable SCRFD+Face engine into memory."""
    global _object_detector, _face_engine, _models_loaded

    with _models_lock:
        preferred_yolo = ACTIVE_VISION_CONFIG.get("yolo_model", "yoloe-26m-seg.pt")
        desired_vocab = sanitize_open_vocab_classes(
            ACTIVE_VISION_CONFIG.get("open_vocab_classes")
        )
        if (
            _models_loaded
            and _object_detector is not None
            and _face_engine is not None
            and not force_reload_yolo
            and not force_reload_face
            and _object_detector.preferred_model == preferred_yolo
        ):
            if _object_detector.is_yoloe and _object_detector.open_vocab_classes != desired_vocab:
                _object_detector.set_open_vocab_classes(desired_vocab)
                with _state_lock:
                    _worker_diagnostics["open_vocab_count"] = len(desired_vocab)
            return True

        print("[Dhatri Vision] Initializing high-accuracy AI engines...")
        try:
            if (
                _object_detector is None
                or force_reload_yolo
                or _object_detector.preferred_model != preferred_yolo
            ):
                detector = ObjectDetector(
                    models_dir=MODELS_DIR,
                    preferred_model=preferred_yolo,
                    device=SAFE_DEVICE,
                    conf_threshold=ACTIVE_VISION_CONFIG["yolo_conf_threshold"],
                    imgsz=ACTIVE_VISION_CONFIG["yolo_imgsz"],
                    open_vocab_classes=desired_vocab,
                )
                detector.load()
                _object_detector = detector
                print(
                    f"[Dhatri Vision] Object Detector ready: {detector.active_model_name} "
                    f"(device={detector.active_device}, fp16={detector.use_fp16}, "
                    f"open_vocab={detector.is_yoloe})"
                )

            if _face_engine is None or force_reload_face:
                if _face_engine is not None:
                    _face_engine.close()
                fe = _build_face_engine()
                _face_engine = fe
                print(f"[Dhatri Vision] Face Engine ready: {fe.backend_name}")

            with _state_lock:
                _worker_diagnostics["yolo_model"] = _object_detector.active_model_name
                _worker_diagnostics["yolo_fp16"] = _object_detector.use_fp16
                _worker_diagnostics["open_vocab"] = _object_detector.is_yoloe
                _worker_diagnostics["open_vocab_count"] = len(
                    _object_detector.open_vocab_classes
                )
                _worker_diagnostics["face_backend"] = _face_engine.backend_name
                _worker_diagnostics["known_people_count"] = len(
                    _face_engine.person_templates
                )
                _worker_diagnostics["known_templates_count"] = sum(
                    len(v) for v in _face_engine.person_templates.values()
                )

            _models_loaded = True
            return True
        except Exception as exc:
            msg = f"Failed to initialize vision models: {exc}"
            print(f"[Dhatri Vision] CRITICAL ERROR: {msg}")
            _emit_worker_status("MODEL_ERROR", msg)
            return False


def _sync_face_diagnostics(fe: FaceEngine) -> Dict[str, int]:
    people = len(fe.person_templates)
    templates = sum(len(v) for v in fe.person_templates.values())
    with _state_lock:
        _worker_diagnostics["known_people_count"] = people
        _worker_diagnostics["known_templates_count"] = templates
    return {"people": people, "templates": templates}


def get_or_load_face_engine() -> FaceEngine:
    """Return active FaceEngine or initialize CPU/OpenVINO face engine on demand."""
    global _face_engine
    if _face_engine is not None:
        return _face_engine
    with _models_lock:
        if _face_engine is None:
            fe = _build_face_engine()
            _face_engine = fe
            _sync_face_diagnostics(fe)
        return _face_engine


def list_unknown_face_clusters(sim_threshold: float = 0.52) -> List[Dict[str, Any]]:
    fe = get_or_load_face_engine()
    return fe.list_unknown_clusters(sim_threshold=sim_threshold)


def promote_unknown_cluster(
    person_name: str, cluster_paths: Sequence[str], max_pick: int = 5
) -> Dict[str, Any]:
    fe = get_or_load_face_engine()
    promoted, failures = fe.promote_unknown_cluster(
        person_name, cluster_paths, max_pick=max_pick
    )
    counts = _sync_face_diagnostics(fe)
    return {"promoted": promoted, "failures": failures, **counts}


def list_face_models() -> List[Dict[str, Any]]:
    from vision_microservice.face_backends import list_available_face_models

    return list_available_face_models(os.path.join(MODELS_DIR, "face"))


def is_vision_active() -> bool:
    """Return True if live webcam capture/inference workers are running."""
    with _workers_lock:
        return any(t.is_alive() for t in _workers) and not shutdown_event.is_set()


def get_latest_raw_frame() -> Optional[np.ndarray]:
    """Return a clean unannotated copy of the latest captured camera frame."""
    with _raw_frame_lock:
        return _latest_raw_frame.copy() if _latest_raw_frame is not None else None


def reload_known_faces() -> Dict[str, int]:
    """Re-scan known_faces/ and update SQLite cache at runtime."""
    fe = get_or_load_face_engine()
    with _models_lock:
        fe.load_known_faces()
        return _sync_face_diagnostics(fe)


def list_enrolled_people() -> List[Dict[str, Any]]:
    fe = get_or_load_face_engine()
    return fe.list_enrolled_people()


def list_unknown_face_captures(limit: int = 60) -> List[str]:
    fe = get_or_load_face_engine()
    return fe.list_unknown_captures(limit=limit)


def inspect_face_frame(
    bgr_frame: np.ndarray, compute_embedding: bool = False
) -> FaceInspectionResult:
    fe = get_or_load_face_engine()
    return fe.inspect_bgr_for_enrollment(bgr_frame, compute_embedding=compute_embedding)


def enroll_face_from_bgr(
    person_name: str,
    bgr_frame: np.ndarray,
    source_tag: str = "cam",
    require_sharp: bool = True,
) -> Dict[str, Any]:
    fe = get_or_load_face_engine()
    saved_path, info = fe.enroll_bgr(
        person_name, bgr_frame, source_tag=source_tag, require_sharp=require_sharp
    )
    counts = _sync_face_diagnostics(fe)
    return {
        "saved_path": saved_path,
        "det_score": info.det_score,
        "sharpness": info.sharpness,
        "high_quality": info.high_quality,
        **counts,
    }


def enroll_face_from_file(person_name: str, image_path: str) -> Dict[str, Any]:
    fe = get_or_load_face_engine()
    saved_path, info = fe.enroll_image_file(person_name, image_path)
    counts = _sync_face_diagnostics(fe)
    return {
        "saved_path": saved_path,
        "det_score": info.det_score,
        "sharpness": info.sharpness,
        "high_quality": info.high_quality,
        **counts,
    }


def promote_unknown_faces(
    person_name: str, filepaths: Sequence[str]
) -> Dict[str, Any]:
    fe = get_or_load_face_engine()
    promoted, failures = fe.promote_unknown_files(person_name, filepaths)
    counts = _sync_face_diagnostics(fe)
    return {"promoted": promoted, "failures": failures, **counts}


def delete_unknown_faces(filepaths: Sequence[str]) -> int:
    fe = get_or_load_face_engine()
    return fe.delete_unknown_files(filepaths)


def delete_enrolled_photo(person_name: str, filepath: str) -> Dict[str, int]:
    fe = get_or_load_face_engine()
    fe.delete_enrolled_photo(person_name, filepath)
    return _sync_face_diagnostics(fe)


def delete_enrolled_person(person_name: str) -> Dict[str, int]:
    fe = get_or_load_face_engine()
    fe.delete_enrolled_person(person_name)
    return _sync_face_diagnostics(fe)


def start_workers(
    camera_index: Optional[int] = None,
    frame_skip: Optional[int] = None,
    face_tolerance: Optional[float] = None,
    **overrides: Any,
) -> None:
    """Start webcam capture and inference worker threads cleanly."""
    with _workers_lock:
        if _workers:
            stop_workers()

        try:
            from config_manager import config

            def _cfg(key: str, default: Any) -> Any:
                return overrides.get(key, config.get("vision", key, default))

            cam = camera_index if camera_index is not None else config.get("vision", "camera_index", 0)
            skip = frame_skip if frame_skip is not None else config.get("vision", "inference_frame_skip", 4)
            tol = face_tolerance if face_tolerance is not None else config.get("vision", "face_match_tolerance", 0.6)
            cfg_kwargs: Dict[str, Any] = {
                "yolo_model": _cfg("yolo_model", "yoloe-26m-seg.pt"),
                "yolo_conf_threshold": _cfg("yolo_conf_threshold", 0.45),
                "yolo_imgsz": _cfg("yolo_imgsz", 640),
                "open_vocab_classes": _cfg("open_vocab_classes", []),
                "face_similarity_threshold": _cfg("face_similarity_threshold", None),
                "capture_width": _cfg("capture_width", 1280),
                "capture_height": _cfg("capture_height", 720),
                "display_width": _cfg("display_width", 1280),
                "display_height": _cfg("display_height", 720),
                "target_fps": _cfg("target_fps", 30),
                "camera_backend": _cfg("camera_backend", "auto"),
                "mirror_feed": _cfg("mirror_feed", True),
                "fit_mode": _cfg("fit_mode", "contain"),
                "display_enhance": _cfg("display_enhance", "none"),
                "overlay_style": _cfg("overlay_style", "hud"),
                "adaptive_frame_skip": _cfg("adaptive_frame_skip", True),
                "face_model": _cfg("face_model", "auto"),
                "secondary_face_model": _cfg("secondary_face_model", "auto"),
                "face_det_model": _cfg("face_det_model", "det_10g.onnx"),
                "face_execution_provider": _cfg("face_execution_provider", "auto"),
                "face_enable_fiqa": _cfg("face_enable_fiqa", True),
                "face_enable_headpose": _cfg("face_enable_headpose", True),
                "face_enable_liveness": _cfg("face_enable_liveness", False),
                "face_liveness_threshold": _cfg("face_liveness_threshold", 0.50),
                "face_live_flip_tta": _cfg("face_live_flip_tta", False),
                "api_host": _cfg("api_host", "127.0.0.1"),
                "api_port": _cfg("api_port", 8000),
            }
        except Exception:
            cam, skip, tol = 0, 4, 0.6
            cfg_kwargs = {
                "yolo_model": overrides.get("yolo_model", "yoloe-26m-seg.pt"),
                "yolo_conf_threshold": overrides.get("yolo_conf_threshold", 0.45),
                "yolo_imgsz": overrides.get("yolo_imgsz", 640),
                "open_vocab_classes": overrides.get("open_vocab_classes", []),
                "face_similarity_threshold": overrides.get("face_similarity_threshold", None),
                "capture_width": overrides.get("capture_width", 1280),
                "capture_height": overrides.get("capture_height", 720),
            }

        update_vision_config(
            camera_index=cam,
            frame_skip=skip,
            face_tolerance=tol if face_tolerance is not None else None,
            **cfg_kwargs,
        )

        _clear_queue(display_queue)
        _clear_queue(inference_queue)
        _reset_runtime_outputs(status="starting")
        shutdown_event.clear()

        t_cam = threading.Thread(target=camera_thread, daemon=True, name="dhatri-vision-cam")
        t_inf = threading.Thread(
            target=inference_worker, daemon=True, name="dhatri-vision-infer"
        )
        t_cam.start()
        t_inf.start()
        _workers.extend([t_cam, t_inf])


def stop_workers() -> None:
    """Stop worker threads cleanly and invalidate stale broadcast state."""
    shutdown_event.set()
    with _workers_lock:
        for t in _workers:
            if t.is_alive():
                t.join(timeout=2.5)
        _workers.clear()

    _clear_queue(display_queue)
    _clear_queue(inference_queue)
    with _raw_frame_lock:
        global _latest_raw_frame
        _latest_raw_frame = None
    if _object_detector is not None:
        _object_detector.tracker.reset()
    if _face_engine is not None:
        _face_engine.reset_tracking()
    _reset_runtime_outputs(status="stopped")


def camera_thread() -> None:
    """Capture aspect-preserved frames continuously with MSMF-first auto negotiation."""
    cam_id = ACTIVE_VISION_CONFIG.get("camera_index", 0)
    cap_w = ACTIVE_VISION_CONFIG.get("capture_width", 1280)
    cap_h = ACTIVE_VISION_CONFIG.get("capture_height", 720)
    target_fps = ACTIVE_VISION_CONFIG.get("target_fps", 30)
    cam_backend = ACTIVE_VISION_CONFIG.get("camera_backend", "auto")

    cam_mgr = CameraManager(
        camera_index=cam_id,
        target_width=cap_w,
        target_height=cap_h,
        target_fps=target_fps,
        backend=cam_backend,
        status_callback=_emit_worker_status,
    )

    if not cam_mgr.open():
        shutdown_event.set()
        return

    with _state_lock:
        _worker_diagnostics["camera_resolution"] = cam_mgr.actual_resolution
        _worker_diagnostics["camera_backend"] = cam_mgr.active_backend
        _worker_diagnostics["camera_fourcc"] = cam_mgr.actual_fourcc

    frame_count = 0
    prev_tiny_gray: Optional[np.ndarray] = None
    while not shutdown_event.is_set():
        ok, packet = cam_mgr.read_frame_packet()
        if not ok or packet is None:
            if cam_mgr.needs_reconnect():
                if not cam_mgr.reconnect(shutdown_event=shutdown_event):
                    shutdown_event.set()
                    break
                with _state_lock:
                    _worker_diagnostics["camera_resolution"] = cam_mgr.actual_resolution
                    _worker_diagnostics["camera_backend"] = cam_mgr.active_backend
                    _worker_diagnostics["camera_fourcc"] = cam_mgr.actual_fourcc
            else:
                time.sleep(0.005)
            continue

        frame = packet["frame"]
        frame_count += 1
        with _state_lock:
            _worker_diagnostics["camera_resolution"] = cam_mgr.actual_resolution
            _worker_diagnostics["capture_fps"] = round(float(cam_mgr.capture_fps), 1)

        with _raw_frame_lock:
            global _latest_raw_frame
            _latest_raw_frame = frame

        skip = int(ACTIVE_VISION_CONFIG.get("inference_frame_skip", INFERENCE_EVERY_N_FRAMES))
        if ACTIVE_VISION_CONFIG.get("adaptive_frame_skip", True):
            tiny = cv2.cvtColor(
                cv2.resize(frame, (80, 45), interpolation=cv2.INTER_NEAREST),
                cv2.COLOR_BGR2GRAY,
            )
            if prev_tiny_gray is not None:
                motion = float(np.mean(cv2.absdiff(tiny, prev_tiny_gray)))
                if motion < 1.8:
                    skip = max(skip, skip * 2)
            prev_tiny_gray = tiny

        if frame_count % max(1, skip) == 0:
            _put_latest(inference_queue, frame)

        _put_latest(display_queue, packet)

    cam_mgr.close()
    print("[Dhatri Vision] Camera capture thread terminated.")


def _build_annotations(
    objects: List[ObjectDetection],
    faces: List[Any],
) -> List[Dict[str, Any]]:
    annotations: List[Dict[str, Any]] = []
    for obj in objects:
        x1, y1, x2, y2 = obj.box
        annotations.append(
            {
                "box": [x1, y1, x2, y2],
                "label": f"{obj.class_name.capitalize()} ({int(round(obj.confidence * 100))}%)",
                "color": (255, 150, 0),
                "kind": "object",
            }
        )
    for face in faces:
        x1, y1, x2, y2 = face.box
        if not getattr(face, "is_live", True):
            annotations.append(
                {
                    "box": [x1, y1, x2, y2],
                    "label": "Spoof Warning",
                    "color": (0, 140, 255),
                    "kind": "spoof",
                }
            )
        elif face.is_known:
            annotations.append(
                {
                    "box": [x1, y1, x2, y2],
                    "label": f"{face.name} ({face.confidence}%)",
                    "color": (0, 220, 100),
                    "kind": "known",
                }
            )
        else:
            cid = getattr(face, "unknown_cluster_id", None)
            lbl = f"Unknown #{cid}" if cid else "Unknown Face"
            annotations.append(
                {
                    "box": [x1, y1, x2, y2],
                    "label": lbl,
                    "color": (0, 0, 255),
                    "kind": "unknown",
                }
            )
    return annotations


def _zone_and_proximity(
    box: Sequence[int], frame_w: int, frame_h: int, is_person: bool = False
) -> Tuple[str, str]:
    x1, y1, x2, y2 = box
    cx = 0.5 * (x1 + x2) / max(1.0, float(frame_w))
    zone = "left" if cx < 0.35 else ("right" if cx > 0.65 else "center")
    area_ratio = (max(1, x2 - x1) * max(1, y2 - y1)) / max(1.0, float(frame_w * frame_h))
    close_thr = 0.14 if is_person else 0.05
    far_thr = 0.025 if is_person else 0.008
    proximity = "close" if area_ratio >= close_thr else ("background" if area_ratio < far_thr else "mid")
    return zone, proximity


def _nearest_person_name(
    obj_box: Sequence[int],
    faces: List[Any],
    frame_w: int,
    frame_h: int,
) -> Optional[str]:
    ox = 0.5 * (obj_box[0] + obj_box[2])
    oy = 0.5 * (obj_box[1] + obj_box[3])
    max_dist = 0.28 * max(frame_w, frame_h)
    best_name: Optional[str] = None
    best_dist = max_dist
    for face in faces:
        if not face.is_known:
            continue
        fx = 0.5 * (face.box[0] + face.box[2])
        fy = 0.5 * (face.box[1] + face.box[3])
        dist = float(np.hypot(ox - fx, oy - fy))
        if dist < best_dist:
            best_dist = dist
            best_name = face.name
    return best_name


def inference_worker() -> None:
    """Run GPU object tracking and CPU face recognition in parallel per frame."""
    global _broadcast_seq

    if not load_models():
        shutdown_event.set()
        return

    print("[Dhatri Vision] Inference worker started — waiting for frames...")
    executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="dhatri-vis")
    last_cycle_ts = time.perf_counter()

    try:
        while not shutdown_event.is_set():
            try:
                frame = inference_queue.get(timeout=0.4)
            except queue.Empty:
                continue

            if _object_detector is None or _face_engine is None:
                continue

            t_start = time.perf_counter()
            enhanced = preprocess_for_inference(frame)
            fh, fw = frame.shape[:2]

            def _run_objects() -> tuple[List[ObjectDetection], float]:
                t0 = time.perf_counter()
                res = _object_detector.detect(enhanced)  # type: ignore[union-attr]
                return res, (time.perf_counter() - t0) * 1000.0

            def _run_face_detect() -> tuple[Any, float]:
                t0 = time.perf_counter()
                dets, kpss = _face_engine.detect_full_frame(enhanced)  # type: ignore[union-attr]
                return (dets, kpss), (time.perf_counter() - t0) * 1000.0

            fut_obj = executor.submit(_run_objects)
            fut_fdet = executor.submit(_run_face_detect)
            objects, obj_ms = fut_obj.result()
            pre_dets, fdet_ms = fut_fdet.result()

            # Single-pass face processing: reuses full-frame SCRFD and adds ROI fallback
            # only for person boxes without a face (no double SCRFD or double track-aging).
            t_frec = time.perf_counter()
            person_boxes = [obj.box for obj in objects if obj.class_name == "person"]
            faces = _face_engine.process_frame(
                enhanced,
                raw_bgr=frame,
                person_boxes=person_boxes,
                precomputed_dets=pre_dets,
            )
            face_ms = fdet_ms + (time.perf_counter() - t_frec) * 1000.0

            total_ms = (time.perf_counter() - t_start) * 1000.0
            now_perf = time.perf_counter()
            cycle_dt = max(1e-3, now_perf - last_cycle_ts)
            last_cycle_ts = now_perf
            eff_fps = 1.0 / cycle_dt

            object_counts: Dict[str, int] = {}
            detected_objects: List[str] = []
            object_details: List[Dict[str, Any]] = []
            for obj in objects:
                object_counts[obj.class_name] = object_counts.get(obj.class_name, 0) + 1
                if obj.class_name not in detected_objects:
                    detected_objects.append(obj.class_name)
                zone, prox = _zone_and_proximity(
                    obj.box, fw, fh, is_person=(obj.class_name == "person")
                )
                near_person = (
                    None
                    if obj.class_name == "person"
                    else _nearest_person_name(obj.box, faces, fw, fh)
                )
                object_details.append(
                    {
                        "name": obj.class_name,
                        "confidence": round(obj.confidence, 3),
                        "zone": zone,
                        "proximity": prox,
                        "near_person": near_person,
                    }
                )

            recognized_faces: List[str] = []
            face_details: List[Dict[str, Any]] = []
            unknown_faces_count = 0
            for face in faces:
                is_live = bool(getattr(face, "is_live", True))
                if face.is_known and is_live:
                    if face.name not in recognized_faces:
                        recognized_faces.append(face.name)
                elif is_live:
                    unknown_faces_count += 1
                f_zone, f_prox = _zone_and_proximity(face.box, fw, fh, is_person=True)
                face_details.append(
                    {
                        "name": face.name,
                        "confidence": face.confidence,
                        "similarity": round(face.similarity, 3),
                        "is_known": bool(face.is_known and is_live),
                        "zone": f_zone,
                        "proximity": f_prox,
                        "track_id": getattr(face, "track_id", None),
                        "quality": round(float(getattr(face, "quality_score", 0.0)), 3),
                        "pose_yaw": getattr(face, "pose_yaw", None),
                        "pose_pitch": getattr(face, "pose_pitch", None),
                        "pose_bucket": getattr(face, "pose_bucket", "frontal"),
                        "is_live": is_live,
                        "liveness_score": round(float(getattr(face, "liveness_score", 1.0)), 3),
                        "is_ambiguous": bool(getattr(face, "is_ambiguous", False)),
                        "unknown_cluster_id": getattr(face, "unknown_cluster_id", None),
                        "model_id": getattr(face, "model_id", "arcface_w600k_r50"),
                    }
                )

            now_wall = time.time()
            active_events = _scene_events.update(recognized_faces, unknown_faces_count, now_wall)

            new_annotations = _build_annotations(objects, faces)
            with shared_annotations["lock"]:
                shared_annotations["boxes"] = new_annotations
                shared_annotations["seq"] = shared_annotations.get("seq", 0) + 1

            telemetry = {
                "inference_ms": round(total_ms, 1),
                "object_ms": round(obj_ms, 1),
                "face_ms": round(face_ms, 1),
                "effective_fps": round(eff_fps, 1),
                "yolo_model": _object_detector.active_model_name,
                "yolo_imgsz": _object_detector.imgsz,
                "open_vocab": _object_detector.is_yoloe,
            }

            with _state_lock:
                _broadcast_seq += 1
                latest_broadcast_data.update(
                    {
                        "timestamp": now_wall,
                        "status": "running",
                        "detected_objects": detected_objects,
                        "object_counts": object_counts,
                        "object_details": object_details,
                        "recognized_faces": recognized_faces,
                        "face_details": face_details,
                        "unknown_faces_count": unknown_faces_count,
                        "scene_events": active_events,
                        "telemetry": telemetry,
                    }
                )
                _worker_diagnostics.update(
                    {
                        "status": "ONLINE",
                        "inference_ms": round(total_ms, 1),
                        "object_ms": round(obj_ms, 1),
                        "face_ms": round(face_ms, 1),
                        "effective_fps": round(eff_fps, 1),
                    }
                )
    finally:
        executor.shutdown(wait=False)
        print("[Dhatri Vision] Inference thread terminated.")


# =============================================================================
#  FASTAPI ENDPOINTS
# =============================================================================

app = FastAPI(title="Vision Microservice API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1",
        "http://localhost",
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://127.0.0.1:8001",
        "http://localhost:8001",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


async def event_generator():
    """Per-client SSE generator keyed on monotonic _broadcast_seq."""
    last_seen_seq = -1
    while not shutdown_event.is_set():
        payload = None
        with _state_lock:
            seq = _broadcast_seq
            if seq != last_seen_seq:
                payload = json.dumps(latest_broadcast_data)
                last_seen_seq = seq
        if payload is not None:
            yield f"data: {payload}\n\n"
        await asyncio.sleep(0.05)


@app.get("/stream")
async def stream():
    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/status")
async def status():
    return JSONResponse(get_latest_broadcast_data())


@app.get("/health")
async def health():
    return JSONResponse(get_vision_diagnostics())


def set_open_vocab_classes(
    raw_classes: Optional[Union[str, Sequence[str]]],
) -> Dict[str, Any]:
    """Update open-vocabulary target classes dynamically and return active class list."""
    update_vision_config(open_vocab_classes=raw_classes if raw_classes is not None else [])
    return {
        "status": "ok",
        "open_vocab": bool(_object_detector.is_yoloe) if _object_detector else is_yoloe_model(
            ACTIVE_VISION_CONFIG["yolo_model"]
        ),
        "classes": list(ACTIVE_VISION_CONFIG["open_vocab_classes"]),
    }


@app.post("/reload_faces")
async def api_reload_faces():
    return JSONResponse(reload_known_faces())


@app.get("/faces")
async def api_list_faces():
    people = list_enrolled_people()
    return JSONResponse(
        {
            "people": [
                {
                    "name": p["name"],
                    "photos": p["count"],
                    "templates": p["templates"],
                    "avg_face_px": p.get("avg_face_px", 0),
                    "weak_profile": p.get("weak_profile", False),
                }
                for p in people
            ]
        }
    )


@app.get("/face_models")
async def api_face_models():
    return JSONResponse({"models": list_face_models()})


@app.get("/unknown_clusters")
async def api_unknown_clusters():
    return JSONResponse({"clusters": list_unknown_face_clusters()})


@app.post("/set_classes")
async def api_set_classes(payload: Dict[str, Any] = Body(...)):
    raw_classes = payload.get("classes") if isinstance(payload, dict) else None
    return JSONResponse(set_open_vocab_classes(raw_classes))


def run_fastapi() -> None:
    host = str(ACTIVE_VISION_CONFIG.get("api_host", "127.0.0.1"))
    port = int(ACTIVE_VISION_CONFIG.get("api_port", 8000))
    print(f"[Dhatri Vision] Starting FastAPI server on http://{host}:{port} ...")
    cfg = uvicorn.Config(app, host=host, port=port, log_level="info")
    server = uvicorn.Server(cfg)
    server.run()


# =============================================================================
#  GUI ANNOTATION RENDERING
# =============================================================================

def draw_annotations(frame: np.ndarray, annotations: List[Dict[str, Any]]) -> np.ndarray:
    """Draw edge-clamped bounding boxes and confidence labels on frame."""
    for ann in annotations:
        x1, y1, x2, y2 = ann["box"]
        label = ann["label"]
        color = ann["color"]

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.52
        thickness = 1
        (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)

        rect_x1 = x1
        rect_y1 = y1 - text_h - 8
        rect_x2 = x1 + text_w + 6
        rect_y2 = y1
        text_y = y1 - 4

        if rect_y1 < 0:
            rect_y1 = y1
            rect_y2 = y1 + text_h + 8
            text_y = y1 + text_h + 4
        if rect_x2 > frame.shape[1]:
            shift = rect_x2 - frame.shape[1]
            rect_x1 -= shift
            rect_x2 -= shift
        if rect_x1 < 0:
            rect_x1 = 0
            rect_x2 = text_w + 6

        cv2.rectangle(frame, (rect_x1, rect_y1), (rect_x2, rect_y2), color, -1)
        cv2.putText(
            frame,
            label,
            (rect_x1 + 3, text_y),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
    return frame


def apply_display_enhancement(frame: np.ndarray, mode: str = "none") -> np.ndarray:
    """Apply optional display-only polish without ever mutating AI inference frames."""
    key = str(mode or "none").strip().lower()
    if frame is None or frame.size == 0 or key == "none":
        return frame
    if key == "crisp":
        blurred = cv2.GaussianBlur(frame, (0, 0), sigmaX=1.0)
        return cv2.addWeighted(frame, 1.32, blurred, -0.32, 0)
    if key == "low_light":
        return preprocess_for_inference(frame)
    return frame


def report_display_fps(fps: float) -> None:
    """Update live playback FPS telemetry separately from AI inference rate."""
    with _state_lock:
        _worker_diagnostics["display_fps"] = round(max(0.0, float(fps)), 1)


def get_display_packet(timeout: float = 0.1) -> Optional[Dict[str, Any]]:
    """Pop newest raw display frame + smoothed vector annotations (zero OpenCV draw/copy)."""
    try:
        item = display_queue.get(timeout=timeout)
    except queue.Empty:
        return None

    if isinstance(item, dict):
        frame = item["frame"]
        seq = int(item.get("seq", 0))
        cap_fps = float(item.get("capture_fps", 0.0))
        res = item.get("resolution", (frame.shape[1], frame.shape[0]))
    else:
        frame = item
        seq = 0
        cap_fps = 0.0
        res = (frame.shape[1], frame.shape[0])

    with shared_annotations["lock"]:
        boxes_to_draw = list(shared_annotations["boxes"])
        ann_seq = int(shared_annotations.get("seq", 0))

    smoothed = _box_smoother.update(frame, boxes_to_draw, ann_seq)
    with _state_lock:
        inf_fps = float(_worker_diagnostics.get("effective_fps", 0.0))
        backend = str(_worker_diagnostics.get("camera_backend", "none"))
    return {
        "frame": frame,
        "annotations": smoothed,
        "seq": seq,
        "capture_fps": cap_fps,
        "inference_fps": inf_fps,
        "resolution": res,
        "backend": backend,
    }


def get_annotated_frame(timeout: float = 0.1) -> Optional[np.ndarray]:
    """Pop latest frame from display_queue and draw smooth interpolated boxes."""
    packet = get_display_packet(timeout=timeout)
    if packet is None:
        return None
    return draw_annotations(packet["frame"].copy(), packet["annotations"])


def main_gui_loop() -> None:
    print("[Dhatri Vision] Initializing GUI window...")
    window_name = "Dhatri Vision Feed"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    while not shutdown_event.is_set():
        frame = get_annotated_frame(timeout=0.1)
        if frame is None:
            if cv2.waitKey(1) & 0xFF == ord("q"):
                shutdown_event.set()
                break
            continue

        cv2.imshow(window_name, frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[Dhatri Vision] Shutting down (user pressed 'q')...")
            shutdown_event.set()
            break

    stop_workers()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    fastapi_thread = threading.Thread(target=run_fastapi, daemon=True)
    fastapi_thread.start()
    start_workers()
    main_gui_loop()
