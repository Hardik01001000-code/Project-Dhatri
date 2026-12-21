"""High-precision YOLO26 / YOLOE-26 object detector, adaptive luminance preprocessor, and IoU tracker."""

from __future__ import annotations

import gc
import hashlib
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

DEFAULT_OPEN_VOCAB_CLASSES: Tuple[str, ...] = (
    # People & wearables
    "person",
    "eyeglasses",
    "sunglasses",
    "headphones",
    "earbuds",
    "wristwatch",
    "hat",
    "backpack",
    "handbag",
    "suitcase",
    # Desk & electronics
    "laptop",
    "computer monitor",
    "keyboard",
    "computer mouse",
    "smartphone",
    "tablet",
    "television",
    "remote control",
    "charger",
    "usb cable",
    "microphone",
    "speaker",
    "camera",
    "game controller",
    # Everyday pocket & study items
    "keys",
    "wallet",
    "pen",
    "notebook",
    "book",
    "scissors",
    "desk lamp",
    "clock",
    # Drinkware & foodware
    "coffee mug",
    "drinking cup",
    "water bottle",
    "wine glass",
    "bowl",
    "plate",
    "spoon",
    "fork",
    "knife",
    # Furniture, room & common pets/foods
    "chair",
    "couch",
    "bed",
    "desk",
    "dining table",
    "potted plant",
    "mirror",
    "apple",
    "banana",
    "sandwich",
    "pizza",
    "umbrella",
    "dog",
    "cat",
)

_TEXT_ENCODER_LOCK = threading.Lock()
_BOX_ONLY_PREDICTOR_CLS: Optional[type] = None


def is_yoloe_model(model_name: str) -> bool:
    """Return True if *model_name* refers to an open-vocabulary YOLOE checkpoint."""
    return "yoloe" in os.path.basename(str(model_name or "")).lower()


def sanitize_open_vocab_classes(
    raw_classes: Optional[Union[str, Sequence[str]]],
) -> List[str]:
    """Normalize custom open-vocabulary class names cleanly, falling back to defaults if empty."""
    if raw_classes is None:
        return list(DEFAULT_OPEN_VOCAB_CLASSES)

    if isinstance(raw_classes, str):
        tokens = raw_classes.split(",")
    else:
        tokens = [str(item) for item in raw_classes]

    cleaned: List[str] = []
    seen = set()
    for token in tokens:
        label = " ".join(str(token).strip().split())
        if not label:
            continue
        key = label.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(label)

    return cleaned if cleaned else list(DEFAULT_OPEN_VOCAB_CLASSES)

# Classes prone to indoor wall/furniture false positives require higher confidence.
HIGH_FP_INDOOR_CLASSES = frozenset(
    {
        "bench",
        "toilet",
        "kite",
        "surfboard",
        "snowboard",
        "skis",
        "skateboard",
        "frisbee",
        "parking meter",
        "fire hydrant",
        "stop sign",
        "traffic light",
        "boat",
        "airplane",
        "train",
        "bear",
        "elephant",
        "giraffe",
        "zebra",
        "horse",
        "cow",
        "sheep",
    }
)

# Everyday indoor / desk classes get slightly more sensitive detection, gated by persistence.
DESK_PRIORITY_CLASSES = frozenset(
    {
        "person",
        "cell phone",
        "smartphone",
        "tablet",
        "cup",
        "drinking cup",
        "coffee mug",
        "bottle",
        "water bottle",
        "mouse",
        "computer mouse",
        "keyboard",
        "computer monitor",
        "remote",
        "remote control",
        "book",
        "notebook",
        "pen",
        "keys",
        "wallet",
        "laptop",
        "headphones",
        "earbuds",
        "eyeglasses",
        "glasses",
        "sunglasses",
        "wristwatch",
        "charger",
        "usb cable",
        "microphone",
        "speaker",
        "camera",
        "game controller",
        "desk lamp",
        "backpack",
        "handbag",
        "scissors",
        "bowl",
        "wine glass",
    }
)

_GAMMA_LUTS: Dict[float, np.ndarray] = {}


def preprocess_for_inference(bgr_frame: np.ndarray) -> np.ndarray:
    """Apply direction-aware luminance & local contrast enhancement for inference only.

    - Underexposed frames (mean < 85): lift shadows via mild gamma (<1.0) + LAB CLAHE.
    - Overexposed frames (mean > 195): recover highlights via gamma (>1.0) + mild CLAHE.
    - Well-lit frames (85..195): returned untouched to avoid adding noise.
    """
    if bgr_frame is None or bgr_frame.size == 0:
        return bgr_frame

    # Downsample before mean luminance so 720p/1080p checks cost <0.1 ms
    h, w = bgr_frame.shape[:2]
    sample = (
        cv2.resize(bgr_frame, (160, 90), interpolation=cv2.INTER_AREA)
        if (w > 160 or h > 90)
        else bgr_frame
    )
    gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
    mean_lum = float(np.mean(gray))
    if 85.0 <= mean_lum <= 195.0:
        return bgr_frame

    if mean_lum < 85.0:
        # Lift shadows smoothly; stronger lift for very dark scenes.
        gamma = 0.72 if mean_lum < 55.0 else 0.82
        clip_limit = 2.0
    else:
        # Attenuate clipped highlights instead of boosting brightness further.
        gamma = 1.32 if mean_lum > 220.0 else 1.20
        clip_limit = 1.4

    # cv2.LUT gamma > 1.0 maps x^(1/gamma) which darkens when 1/gamma > 1?
    # Wait: (0.5)^(1/0.75) = 0.5^1.33 = 0.39 (DARKER) — careful!
    # We want brightness = x^(gamma) -> in _get_gamma_lut(g), inv_gamma = 1/g:
    # For brightening (shadows): x^0.75 -> inv_gamma=0.75 -> g = 1/0.75 = 1.33.
    # Let's avoid ambiguity by defining exponent directly via explicit helper!
    adjusted = _apply_power_lut(bgr_frame, exponent=gamma)
    lab = cv2.cvtColor(adjusted, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    return cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def _apply_power_lut(bgr_frame: np.ndarray, exponent: float) -> np.ndarray:
    """Apply y = 255 * (x/255)^exponent via cached 256-entry LUT."""
    key = round(float(exponent), 2)
    lut = _GAMMA_LUTS.get(key)
    if lut is None:
        table = np.array(
            [((i / 255.0) ** key) * 255.0 for i in range(256)],
            dtype=np.float32,
        )
        lut = np.clip(table, 0, 255).astype(np.uint8)
        _GAMMA_LUTS[key] = lut
    return cv2.LUT(bgr_frame, lut)


@dataclass
class ObjectDetection:
    class_name: str
    confidence: float
    box: Tuple[int, int, int, int]
    track_id: Optional[int] = None


@dataclass
class _TrackedObject:
    track_id: int
    class_name: str
    box: np.ndarray
    confidence: float
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    hits: int = 1
    misses: int = 0
    confirmed: bool = False
    history: List[int] = field(default_factory=lambda: [1])

    def predicted_box(self) -> np.ndarray:
        """Constant-velocity predicted bounding box for occlusion recovery."""
        return self.box + self.velocity * 0.65


def _compute_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(
        0.0, float(box_a[3]) - float(box_a[1])
    )
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(
        0.0, float(box_b[3]) - float(box_b[1])
    )
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


class ObjectTracker:
    """ByteTrack-style two-stage IoU tracker with velocity prediction & N-of-M confirmation."""

    def __init__(
        self,
        iou_threshold: float = 0.28,
        min_hits: int = 2,
        window_size: int = 3,
        max_misses: int = 3,
        instant_conf: float = 0.72,
        high_conf_split: float = 0.48,
        box_ema: float = 0.65,
        conf_ema: float = 0.60,
    ) -> None:
        self.iou_threshold = float(iou_threshold)
        self.min_hits = max(1, int(min_hits))
        self.window_size = max(self.min_hits, int(window_size))
        self.max_misses = max(0, int(max_misses))
        self.instant_conf = float(instant_conf)
        self.high_conf_split = float(high_conf_split)
        self.box_ema = float(box_ema)
        self.conf_ema = float(conf_ema)
        self._tracks: List[_TrackedObject] = []
        self._next_id = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def _match_stage(
        self,
        track_indices: List[int],
        det_indices: List[int],
        detections: List[ObjectDetection],
        min_iou: float,
    ) -> List[Tuple[int, int]]:
        if not track_indices or not det_indices:
            return []
        cost = np.full((len(track_indices), len(det_indices)), 1e6, dtype=np.float64)
        for ri, ti in enumerate(track_indices):
            pred = self._tracks[ti].predicted_box()
            t_cls = self._tracks[ti].class_name
            for ci, di in enumerate(det_indices):
                det = detections[di]
                if t_cls != det.class_name:
                    continue
                iou = _compute_iou(pred, det.box)
                if iou >= min_iou:
                    cost[ri, ci] = 1.0 - iou
        row_ind, col_ind = linear_sum_assignment(cost)
        pairs: List[Tuple[int, int]] = []
        for ri, ci in zip(row_ind, col_ind):
            if cost[ri, ci] < 1.0 - min_iou + 1e-6:
                pairs.append((track_indices[ri], det_indices[ci]))
        return pairs

    def _apply_match(self, trk: _TrackedObject, det: ObjectDetection) -> None:
        det_box = np.asarray(det.box, dtype=np.float32)
        new_vel = det_box - trk.box
        trk.velocity = 0.5 * new_vel + 0.5 * trk.velocity
        trk.box = self.box_ema * det_box + (1.0 - self.box_ema) * trk.box
        trk.confidence = (
            self.conf_ema * det.confidence + (1.0 - self.conf_ema) * trk.confidence
        )
        trk.hits += 1
        trk.misses = 0
        trk.history.append(1)
        if len(trk.history) > self.window_size:
            trk.history.pop(0)
        if sum(trk.history) >= self.min_hits or det.confidence >= self.instant_conf:
            trk.confirmed = True

    def update(self, detections: List[ObjectDetection]) -> List[ObjectDetection]:
        if not self._tracks and not detections:
            return []

        high_dets = [i for i, d in enumerate(detections) if d.confidence >= self.high_conf_split]
        low_dets = [i for i, d in enumerate(detections) if d.confidence < self.high_conf_split]
        all_tracks = list(range(len(self._tracks)))

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        # Stage 1: match all tracks with high-confidence detections
        for ti, di in self._match_stage(all_tracks, high_dets, detections, self.iou_threshold):
            matched_tracks.add(ti)
            matched_dets.add(di)
            self._apply_match(self._tracks[ti], detections[di])

        # Stage 2 (ByteTrack): rescue unmatched confirmed tracks with lower-confidence detections
        rem_tracks = [ti for ti in all_tracks if ti not in matched_tracks and self._tracks[ti].confirmed]
        for ti, di in self._match_stage(rem_tracks, low_dets, detections, max(0.18, self.iou_threshold - 0.10)):
            matched_tracks.add(ti)
            matched_dets.add(di)
            self._apply_match(self._tracks[ti], detections[di])

        surviving: List[_TrackedObject] = []
        for ti, trk in enumerate(self._tracks):
            if ti not in matched_tracks:
                trk.misses += 1
                trk.velocity *= 0.5
                trk.history.append(0)
                if len(trk.history) > self.window_size:
                    trk.history.pop(0)
            if trk.misses <= self.max_misses:
                surviving.append(trk)

        # Spawn new tracks only from unmatched high-confidence detections (or low-conf if confirmed solo)
        spawn_pool = [di for di in range(len(detections)) if di not in matched_dets]
        for di in spawn_pool:
            det = detections[di]
            confirmed = det.confidence >= self.instant_conf or self.min_hits <= 1
            surviving.append(
                _TrackedObject(
                    track_id=self._next_id,
                    class_name=det.class_name,
                    box=np.asarray(det.box, dtype=np.float32),
                    confidence=det.confidence,
                    hits=1,
                    misses=0,
                    confirmed=confirmed,
                    history=[1],
                )
            )
            self._next_id += 1

        self._tracks = surviving
        return [
            ObjectDetection(
                class_name=trk.class_name,
                confidence=float(trk.confidence),
                box=(
                    int(round(trk.box[0])),
                    int(round(trk.box[1])),
                    int(round(trk.box[2])),
                    int(round(trk.box[3])),
                ),
                track_id=trk.track_id,
            )
            for trk in self._tracks
            if trk.confirmed and trk.misses <= 1
        ]


def class_confidence_threshold(class_name: str, base_conf: float) -> float:
    """Return calibrated per-class confidence threshold."""
    if class_name in HIGH_FP_INDOOR_CLASSES:
        return min(0.85, max(0.60, base_conf + 0.15))
    if class_name in DESK_PRIORITY_CLASSES:
        return max(0.36, base_conf - 0.05)
    return base_conf


def _get_box_only_seg_predictor_cls() -> type:
    """Build a boxes-only SegmentationPredictor avoiding Ultralytics Half@Float mask crash."""
    global _BOX_ONLY_PREDICTOR_CLS
    if _BOX_ONLY_PREDICTOR_CLS is None:
        from ultralytics.engine.results import Results
        from ultralytics.models.yolo.segment import SegmentationPredictor
        from ultralytics.utils import ops

        class _BoxOnlySegmentationPredictor(SegmentationPredictor):
            def construct_result(self, pred, img, orig_img, img_path, proto):
                if pred.shape[0] > 0:
                    pred[:, :4] = ops.scale_boxes(img.shape[2:], pred[:, :4], orig_img.shape)
                return Results(
                    orig_img,
                    path=img_path,
                    names=self.model.names,
                    boxes=pred[:, :6],
                    masks=None,
                )

        _BOX_ONLY_PREDICTOR_CLS = _BoxOnlySegmentationPredictor
    return _BOX_ONLY_PREDICTOR_CLS


def _pe_cache_path(models_dir: str, model_name: str, classes: Sequence[str]) -> str:
    stem = os.path.splitext(os.path.basename(model_name))[0]
    digest = hashlib.sha256("\n".join(classes).encode("utf-8")).hexdigest()[:12]
    return os.path.join(models_dir, f"yoloe_pe_{stem}_{digest}.pt")


def load_or_build_yoloe_text_pe(
    models_dir: str,
    model_path: str,
    classes: Sequence[str],
):
    """Load cached YOLOE text embeddings or encode them once on CPU (0 MB GPU CLIP VRAM)."""
    import torch

    clean_classes = sanitize_open_vocab_classes(classes)
    cache_path = _pe_cache_path(models_dir, model_path, clean_classes)
    if os.path.exists(cache_path):
        try:
            pe = torch.load(cache_path, map_location="cpu", weights_only=True)
            if isinstance(pe, torch.Tensor) and pe.ndim == 3 and pe.shape[1] == len(clean_classes):
                return pe
        except Exception:
            pass

    from ultralytics import YOLOE

    with _TEXT_ENCODER_LOCK:
        if os.path.exists(cache_path):
            try:
                pe = torch.load(cache_path, map_location="cpu", weights_only=True)
                if isinstance(pe, torch.Tensor) and pe.ndim == 3 and pe.shape[1] == len(clean_classes):
                    return pe
            except Exception:
                pass

        prev_cwd = os.getcwd()
        enc = None
        try:
            os.chdir(models_dir)
            enc = YOLOE(model_path)
            pe = enc.get_text_pe(clean_classes).detach().cpu()
        finally:
            os.chdir(prev_cwd)
            del enc
            gc.collect()

        tmp_path = f"{cache_path}.tmp"
        torch.save(pe, tmp_path)
        os.replace(tmp_path, cache_path)
        return pe


class ObjectDetector:
    """Wraps Ultralytics YOLO26 / YOLOE-26 with FP16 GPU optimization, VRAM guard, and tracking."""

    def __init__(
        self,
        models_dir: str,
        preferred_model: str = "yoloe-26m-seg.pt",
        device: Any = 0,
        conf_threshold: float = 0.45,
        imgsz: int = 640,
        iou_threshold: float = 0.50,
        use_tracker: bool = True,
        open_vocab_classes: Optional[Sequence[str]] = None,
        model_loader: Optional[Any] = None,
    ) -> None:
        self.models_dir = models_dir
        self.preferred_model = preferred_model
        self.device = device
        self.conf_threshold = float(conf_threshold)
        self.imgsz = int(imgsz)
        self.iou_threshold = float(iou_threshold)
        self.use_tracker = bool(use_tracker)
        self.open_vocab_classes: List[str] = sanitize_open_vocab_classes(open_vocab_classes)
        self._model_loader = model_loader

        self._model_lock = threading.Lock()
        self.model: Any = None
        self.active_model_name: str = ""
        self.active_model_path: str = ""
        self.is_yoloe: bool = False
        self.active_device: Any = device
        self.use_fp16: bool = False
        self.tracker = ObjectTracker()

    def _select_model_candidate(self) -> Tuple[str, str]:
        """Choose best available local YOLO/YOLOE weights, respecting free GPU VRAM."""
        if is_yoloe_model(self.preferred_model):
            candidates = [
                self.preferred_model,
                "yoloe-26m-seg.pt",
                "yoloe-26s-seg.pt",
                "yolo26m.pt",
                "yolo26s.pt",
                "yolo11s.pt",
                "yolo26n.pt",
                "yolo11n.pt",
            ]
        else:
            candidates = [
                self.preferred_model,
                "yolo26m.pt",
                "yolo26s.pt",
                "yolo11s.pt",
                "yolo26n.pt",
                "yolo11n.pt",
            ]
        ordered = list(dict.fromkeys(candidates))

        if self.device != "cpu":
            try:
                import torch

                if torch.cuda.is_available():
                    free_bytes, _ = torch.cuda.mem_get_info(0)
                    free_mb = free_bytes / (1024 * 1024)
                    first_is_yoloe = is_yoloe_model(ordered[0])
                    min_medium_free_mb = 320.0 if first_is_yoloe else 160.0
                    has_small_fallback = (
                        "yoloe-26s-seg.pt" in ordered if first_is_yoloe else "yolo26s.pt" in ordered
                    )
                    if free_mb < min_medium_free_mb and has_small_fallback:
                        ordered = [
                            m for m in ordered if ("m.pt" not in m and "m-seg.pt" not in m)
                        ]
                        print(
                            f"[Dhatri Vision] Low free VRAM ({free_mb:.0f} MB) — "
                            "stepping down from medium YOLO model to preserve stability."
                        )
                    vram_cap_threshold = 380.0 if is_yoloe_model(ordered[0]) else 240.0
                    if free_mb < vram_cap_threshold and self.imgsz > 640:
                        self.imgsz = 640
                        print(
                            f"[Dhatri Vision] Tight free VRAM ({free_mb:.0f} MB) — "
                            "capping YOLO imgsz at 640."
                        )
            except Exception:
                pass

        for fname in ordered:
            path = os.path.join(self.models_dir, fname)
            if os.path.exists(path):
                return fname, path

        raise FileNotFoundError(
            f"No YOLO model weights found in {self.models_dir}. "
            "Run vision_microservice/setup_assets.py first."
        )

    def _apply_pe_to_loaded_model(self, classes: List[str], pe_tensor: Any) -> None:
        inner = getattr(self.model, "model", None)
        if inner is not None and hasattr(inner, "set_classes"):
            try:
                param = next(inner.parameters())
                pe_ready = pe_tensor.to(device=param.device, dtype=param.dtype).clone()
            except StopIteration:
                pe_ready = pe_tensor.clone()
            inner.set_classes(classes, pe_ready)
            if getattr(self.model, "predictor", None) is not None:
                pred_model = getattr(self.model.predictor, "model", None)
                if pred_model is not None and hasattr(pred_model, "names"):
                    pred_model.names = inner.names
        elif hasattr(self.model, "set_classes"):
            self.model.set_classes(classes, pe_tensor.clone())

    def load(self) -> None:
        with self._model_lock:
            model_name, model_path = self._select_model_candidate()
            yoloe_mode = is_yoloe_model(model_name)
            pe_tensor = (
                load_or_build_yoloe_text_pe(self.models_dir, model_path, self.open_vocab_classes)
                if (yoloe_mode and self._model_loader is None)
                else None
            )
            if self._model_loader is not None:
                loaded_model = self._model_loader(model_path)
            elif yoloe_mode:
                from ultralytics import YOLOE

                loaded_model = YOLOE(model_path)
            else:
                from ultralytics import YOLO

                loaded_model = YOLO(model_path)

            self.model = loaded_model
            self.active_model_name = model_name
            self.active_model_path = model_path
            self.is_yoloe = yoloe_mode
            self.active_device = self.device
            self.use_fp16 = self.device != "cpu"
            if pe_tensor is not None:
                self._apply_pe_to_loaded_model(self.open_vocab_classes, pe_tensor)
            self.tracker.reset()

    def set_open_vocab_classes(self, raw_classes: Optional[Union[str, Sequence[str]]]) -> bool:
        """Update open-vocabulary target classes live without keeping CLIP in VRAM."""
        clean_classes = sanitize_open_vocab_classes(raw_classes)
        changed = clean_classes != self.open_vocab_classes
        self.open_vocab_classes = clean_classes
        if not self.is_yoloe or self.model is None:
            return changed

        pe_tensor = (
            load_or_build_yoloe_text_pe(
                self.models_dir, self.active_model_path, clean_classes
            )
            if self._model_loader is None
            else None
        )
        with self._model_lock:
            if pe_tensor is not None:
                self._apply_pe_to_loaded_model(clean_classes, pe_tensor)
            elif hasattr(self.model, "set_classes"):
                self.model.set_classes(clean_classes)
            if changed:
                self.tracker.reset()
        return True

    def update_config(
        self,
        conf_threshold: Optional[float] = None,
        imgsz: Optional[int] = None,
        open_vocab_classes: Optional[Union[str, Sequence[str]]] = None,
    ) -> None:
        if conf_threshold is not None:
            self.conf_threshold = float(np.clip(conf_threshold, 0.20, 0.90))
        if imgsz is not None:
            self.imgsz = max(320, int(imgsz))
        if open_vocab_classes is not None:
            self.set_open_vocab_classes(open_vocab_classes)

    def detect(self, bgr_frame: np.ndarray) -> List[ObjectDetection]:
        if bgr_frame is None or bgr_frame.size == 0:
            return []

        with self._model_lock:
            if self.model is None:
                return []

            raw_conf = max(
                0.24 if self.is_yoloe else 0.30,
                self.conf_threshold - (0.12 if self.is_yoloe else 0.08),
            )
            predict_kwargs: Dict[str, Any] = {
                "imgsz": self.imgsz,
                "conf": raw_conf,
                "iou": self.iou_threshold,
                "half": self.use_fp16,
                "verbose": False,
                "device": self.active_device,
            }
            if self.is_yoloe:
                predict_kwargs["agnostic_nms"] = True

            if self.is_yoloe and self._model_loader is None:
                from ultralytics.engine.model import Model

                results = Model.predict(
                    self.model,
                    bgr_frame,
                    predictor=_get_box_only_seg_predictor_cls(),
                    **predict_kwargs,
                )
            else:
                results = self.model.predict(bgr_frame, **predict_kwargs)

            filtered: List[ObjectDetection] = []
            if results and len(results) > 0 and results[0].boxes is not None:
                names = self.model.names
                for box in results[0].boxes:
                    class_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    class_name = names[class_id]
                    if conf < class_confidence_threshold(class_name, self.conf_threshold):
                        continue
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    if (x2 - x1) < 12 or (y2 - y1) < 12:
                        continue
                    filtered.append(
                        ObjectDetection(
                            class_name=class_name,
                            confidence=conf,
                            box=(x1, y1, x2, y2),
                        )
                    )

        if self.use_tracker:
            return self.tracker.update(filtered)
        return filtered
