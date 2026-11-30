"""High-precision SCRFD + ArcFace ResNet-50 face engine with 5-pt alignment and SQLite cache."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

ARCFACE_MODEL_ID = "arcface_w600k_r50"
ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


_INVALID_PERSON_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def sanitize_person_name(raw_name: str) -> str:
    """Validate and normalize an enrolled person's folder/label name safely."""
    cleaned = " ".join(str(raw_name or "").strip().split())
    if not cleaned:
        raise ValueError("Please enter a person's name.")
    if cleaned in (".", "..") or cleaned.lower() == "unknown":
        raise ValueError(f"'{cleaned}' is not a valid person name.")
    if _INVALID_PERSON_CHARS_RE.search(cleaned):
        raise ValueError(
            "Person name cannot contain path separators or special characters (< > : \" / \\ | ? *)."
        )
    if len(cleaned) > 64:
        raise ValueError("Person name must be 64 characters or fewer.")
    return cleaned


def _safe_write_jpg(out_path: str, bgr_image: np.ndarray, quality: int = 95) -> None:
    """Write BGR image to JPEG supporting Unicode Windows file paths."""
    ok, encoded = cv2.imencode(".jpg", bgr_image, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError(f"Failed to encode JPEG image for {out_path}")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as handle:
        handle.write(encoded.tobytes())


def _is_within_dir(path: str, root_dir: str) -> bool:
    """Return True if *path* resolves cleanly inside *root_dir*."""
    try:
        real_root = os.path.abspath(root_dir)
        real_path = os.path.abspath(path)
        return os.path.commonpath([real_root, real_path]) == real_root and real_path != real_root
    except ValueError:
        return False


def similarity_to_confidence(similarity: float, threshold: float = 0.40) -> int:
    """Smooth, cliff-free mapping from ArcFace cosine similarity to 0..100%."""
    sim = float(np.clip(similarity, -1.0, 1.0))
    thr = float(np.clip(threshold, 0.10, 0.90))
    if sim >= thr:
        # Maps [thr .. 0.78] smoothly into [55 .. 100]
        span = max(0.15, 0.78 - thr)
        norm = min(1.0, (sim - thr) / span)
        return min(100, int(round(55.0 + 45.0 * (norm ** 0.75))))
    if sim <= 0.0:
        return 0
    return max(0, int(round(54.0 * (sim / thr))))


def _iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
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


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_image_exif_bgr(filepath: str, max_dim: int = 1280) -> np.ndarray:
    """Load image with EXIF orientation applied and proportional cap to prevent CPU stalls."""
    with Image.open(filepath) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        w, h = img.size
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            img = img.resize(
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                Image.Resampling.LANCZOS,
            )
        rgb = np.asarray(img)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def estimate_arcface_affine(kps: np.ndarray) -> Optional[np.ndarray]:
    """Compute 2x3 similarity transform matrix aligning 5 keypoints to ArcFace 112x112."""
    pts = np.asarray(kps, dtype=np.float32).reshape(5, 2)
    mat, _ = cv2.estimateAffinePartial2D(pts, ARCFACE_DST, method=cv2.LMEDS)
    if mat is None:
        mat, _ = cv2.estimateAffinePartial2D(pts, ARCFACE_DST)
    return mat


def assess_face_quality(
    bgr_frame: np.ndarray,
    box: Tuple[int, int, int, int],
    kps: np.ndarray,
    min_size: int = 44,
    min_sharpness: float = 45.0,
) -> Tuple[bool, bool, float]:
    """Evaluate face crop sharpness and frontalness.

    Returns:
        (is_acceptable_for_save, is_high_quality_for_learning, sharpness)
    """
    h, w = bgr_frame.shape[:2]
    x1, y1, x2, y2 = box
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(w, x2), min(h, y2)
    fw, fh = cx2 - cx1, cy2 - cy1
    if fw < min_size or fh < min_size:
        return False, False, 0.0

    crop = bgr_frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return False, False, 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # Normalize large high-res face crops to a consistent 160px max side so
    # smartphone/webcam portraits are evaluated at the same spatial scale.
    max_side = max(fw, fh)
    if max_side > 160:
        scale = 160.0 / float(max_side)
        gray = cv2.resize(
            gray,
            (max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # 5-point landmark frontal pose symmetry check
    eye_dx = float(kps[1, 0] - kps[0, 0])
    eye_dy = abs(float(kps[1, 1] - kps[0, 1]))
    is_frontal = False
    if eye_dx > 8.0 and (eye_dy / eye_dx) < 0.45:
        nose_ratio = float(kps[2, 0] - kps[0, 0]) / eye_dx
        is_frontal = 0.20 <= nose_ratio <= 0.80

    acceptable = sharpness >= min_sharpness and fw >= min_size and fh >= min_size
    high_quality = (
        sharpness >= max(60.0, min_sharpness * 1.25)
        and fw >= 80
        and fh >= 80
        and is_frontal
    )
    return acceptable, high_quality, sharpness


@dataclass
class FaceRecognitionResult:
    box: Tuple[int, int, int, int]
    det_score: float
    name: str
    similarity: float
    confidence: int
    is_known: bool
    is_good_quality: bool


@dataclass
class FaceInspectionResult:
    face_count: int
    best_box: Optional[Tuple[int, int, int, int]]
    best_kps: Optional[np.ndarray]
    det_score: float
    acceptable: bool
    high_quality: bool
    sharpness: float
    status_text: str
    embedding: Optional[np.ndarray] = None


@dataclass
class _FaceTrack:
    track_id: int
    box: Tuple[int, int, int, int]
    name: str = "Unknown"
    similarity: float = 0.0
    confidence: int = 0
    is_known: bool = False
    embedding: Optional[np.ndarray] = None
    frames_since_embed: int = 0
    recent_votes: List[Tuple[str, float]] = field(default_factory=list)
    misses: int = 0


class FaceEmbeddingCacheDB:
    """SQLite persistence for enrolled face embeddings inside vision_memory.db."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=5.0)

    def _init_schema(self) -> None:
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS face_embeddings_cache (
                    filepath TEXT PRIMARY KEY,
                    person_name TEXT NOT NULL,
                    file_sha256 TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS unknown_faces_cache (
                    filepath TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    def get_embedding(
        self, filepath: str, person_name: str, file_sha256: str, model_id: str
    ) -> Optional[np.ndarray]:
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT embedding FROM face_embeddings_cache
                WHERE filepath = ? AND person_name = ? AND file_sha256 = ? AND model_id = ?
                """,
                (filepath, person_name, file_sha256, model_id),
            ).fetchone()
        finally:
            conn.close()
        if row is None:
            return None
        arr = np.frombuffer(row[0], dtype=np.float32).copy()
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 0.0 else None

    def put_embedding(
        self,
        filepath: str,
        person_name: str,
        file_sha256: str,
        model_id: str,
        embedding: np.ndarray,
    ) -> None:
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO face_embeddings_cache
                    (filepath, person_name, file_sha256, model_id, embedding, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(filepath) DO UPDATE SET
                    person_name = excluded.person_name,
                    file_sha256 = excluded.file_sha256,
                    model_id = excluded.model_id,
                    embedding = excluded.embedding,
                    updated_at = excluded.updated_at
                """,
                (filepath, person_name, file_sha256, model_id, vec.tobytes(), time.time()),
            )
            conn.commit()
        finally:
            conn.close()

    def prune_missing(self, valid_paths: set[str], model_id: str) -> None:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT filepath FROM face_embeddings_cache WHERE model_id = ?",
                (model_id,),
            ).fetchall()
            stale = [(r[0],) for r in rows if r[0] not in valid_paths]
            if stale:
                conn.executemany(
                    "DELETE FROM face_embeddings_cache WHERE filepath = ?", stale
                )
                conn.commit()
        finally:
            conn.close()

    def load_unknown_embeddings(
        self, model_id: str, max_items: int = 200
    ) -> List[np.ndarray]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT filepath, embedding FROM unknown_faces_cache
                WHERE model_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (model_id, max_items),
            ).fetchall()
            embeddings: List[np.ndarray] = []
            missing: List[Tuple[str]] = []
            for fpath, blob in rows:
                if os.path.exists(fpath):
                    arr = np.frombuffer(blob, dtype=np.float32).copy()
                    norm = float(np.linalg.norm(arr))
                    if norm > 0.0:
                        embeddings.append(arr / norm)
                else:
                    missing.append((fpath,))
            if missing:
                conn.executemany(
                    "DELETE FROM unknown_faces_cache WHERE filepath = ?", missing
                )
                conn.commit()
            return embeddings
        finally:
            conn.close()

    def put_unknown_embedding(
        self, filepath: str, model_id: str, embedding: np.ndarray
    ) -> None:
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        conn = self._connect()
        try:
            conn.execute(
                """
                INSERT INTO unknown_faces_cache (filepath, model_id, embedding, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(filepath) DO UPDATE SET
                    model_id = excluded.model_id,
                    embedding = excluded.embedding,
                    created_at = excluded.created_at
                """,
                (os.path.abspath(filepath), model_id, vec.tobytes(), time.time()),
            )
            conn.commit()
        finally:
            conn.close()

    def delete_unknown_embeddings(self, filepaths: Sequence[str]) -> None:
        targets = []
        for p in filepaths:
            targets.append((os.path.abspath(p),))
            targets.append((p,))
        if not targets:
            return
        conn = self._connect()
        try:
            conn.executemany(
                "DELETE FROM unknown_faces_cache WHERE filepath = ?", targets
            )
            conn.commit()
        finally:
            conn.close()


def _make_cpu_session_options(ort_mod: Any) -> Any:
    """Cap ONNX CPU intra-op threads so Listen & Brain retain CPU headroom."""
    opts = ort_mod.SessionOptions()
    cpus = os.cpu_count() or 4
    opts.intra_op_num_threads = 4 if cpus >= 6 else max(1, cpus // 2)
    opts.inter_op_num_threads = 1
    return opts


class SCRFDDetector:
    """ONNXRuntime SCRFD-10GF face & 5-landmark detector."""

    def __init__(self, model_path: str, nms_threshold: float = 0.40) -> None:
        import onnxruntime as ort

        ort.set_default_logger_severity(3)
        self.session = ort.InferenceSession(
            model_path,
            sess_options=_make_cpu_session_options(ort),
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.nms_threshold = float(nms_threshold)
        self._anchor_cache: Dict[Tuple[int, int, int], np.ndarray] = {}

    def _get_anchors(self, fm_h: int, fm_w: int, stride: int) -> np.ndarray:
        key = (fm_h, fm_w, stride)
        cached = self._anchor_cache.get(key)
        if cached is None:
            centers = np.stack(np.mgrid[:fm_h, :fm_w][::-1], axis=-1).astype(np.float32)
            centers = (centers * stride).reshape((-1, 2))
            centers = np.stack([centers, centers], axis=1).reshape((-1, 2))
            self._anchor_cache[key] = centers
            cached = centers
        return cached

    def detect(
        self,
        bgr_frame: np.ndarray,
        score_threshold: float = 0.45,
        target_width: int = 640,
    ) -> Tuple[np.ndarray, np.ndarray]:
        h, w = bgr_frame.shape[:2]
        if h == 0 or w == 0:
            return np.zeros((0, 5), dtype=np.float32), np.zeros((0, 5, 2), dtype=np.float32)

        # Pick multiple-of-32 input height matching frame aspect ratio (640x384 for 16:9, 640x640 for 1:1)
        iw = target_width
        ih = int(np.ceil((iw * (h / float(w))) / 32.0) * 32)
        ih = int(np.clip(ih, 320, 640))

        im_ratio = h / float(w)
        model_ratio = ih / float(iw)
        if im_ratio > model_ratio:
            new_h = ih
            new_w = max(1, int(round(new_h / im_ratio)))
        else:
            new_w = iw
            new_h = max(1, int(round(new_w * im_ratio)))

        det_scale = float(new_h) / float(h)
        interp = cv2.INTER_AREA if det_scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(bgr_frame, (new_w, new_h), interpolation=interp)
        det_img = np.zeros((ih, iw, 3), dtype=np.uint8)
        det_img[:new_h, :new_w, :] = resized

        blob = cv2.dnn.blobFromImage(
            det_img, 1.0 / 128.0, (iw, ih), (127.5, 127.5, 127.5), swapRB=True
        )
        outs = self.session.run(None, {self.input_name: blob})

        strides = (8, 16, 32)
        fmc = 3
        scores_list, bboxes_list, kpss_list = [], [], []
        for idx, stride in enumerate(strides):
            scores = outs[idx].reshape(-1)
            bbox_preds = outs[idx + fmc] * stride
            kps_preds = outs[idx + fmc * 2] * stride
            fm_h, fm_w = ih // stride, iw // stride
            anchors = self._get_anchors(fm_h, fm_w, stride)
            pos = np.where(scores >= score_threshold)[0]
            if len(pos) == 0:
                continue

            scores_list.append(scores[pos])
            cx = anchors[pos, 0]
            cy = anchors[pos, 1]
            b = bbox_preds[pos]
            bboxes_list.append(
                np.stack(
                    [cx - b[:, 0], cy - b[:, 1], cx + b[:, 2], cy + b[:, 3]], axis=-1
                )
                / det_scale
            )
            k = kps_preds[pos]
            kps = np.zeros((len(pos), 5, 2), dtype=np.float32)
            for j in range(5):
                kps[:, j, 0] = (cx + k[:, 2 * j]) / det_scale
                kps[:, j, 1] = (cy + k[:, 2 * j + 1]) / det_scale
            kpss_list.append(kps)

        if not scores_list:
            return np.zeros((0, 5), dtype=np.float32), np.zeros((0, 5, 2), dtype=np.float32)

        scores = np.concatenate(scores_list)
        bboxes = np.concatenate(bboxes_list, axis=0)
        kpss = np.concatenate(kpss_list, axis=0)

        order = scores.argsort()[::-1]
        scores = scores[order]
        bboxes = bboxes[order]
        kpss = kpss[order]

        boxes_xywh = [
            [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]
            for b in bboxes
        ]
        keep = cv2.dnn.NMSBoxes(
            boxes_xywh, scores.tolist(), score_threshold, self.nms_threshold
        )
        if len(keep) == 0:
            return np.zeros((0, 5), dtype=np.float32), np.zeros((0, 5, 2), dtype=np.float32)

        keep_idx = np.asarray(keep).reshape(-1)
        dets = np.hstack([bboxes[keep_idx], scores[keep_idx, None]])
        return dets, kpss[keep_idx]


class ArcFaceEmbedder:
    """ONNXRuntime ArcFace ResNet-50 512-d face embedder."""

    def __init__(self, model_path: str) -> None:
        import onnxruntime as ort

        ort.set_default_logger_severity(3)
        self.session = ort.InferenceSession(
            model_path,
            sess_options=_make_cpu_session_options(ort),
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def embed_aligned(self, aligned_bgr_112: np.ndarray, flip_tta: bool = False) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(
            aligned_bgr_112,
            1.0 / 127.5,
            (112, 112),
            (127.5, 127.5, 127.5),
            swapRB=True,
        )
        emb = self.session.run(None, {self.input_name: blob})[0][0].astype(np.float32)
        if flip_tta:
            flipped = cv2.flip(aligned_bgr_112, 1)
            blob_f = cv2.dnn.blobFromImage(
                flipped,
                1.0 / 127.5,
                (112, 112),
                (127.5, 127.5, 127.5),
                swapRB=True,
            )
            emb_f = self.session.run(None, {self.input_name: blob_f})[0][0].astype(np.float32)
            emb = 0.5 * emb + 0.5 * emb_f
        norm = float(np.linalg.norm(emb))
        return emb / norm if norm > 0.0 else emb


class FaceEngine:
    """End-to-end face detection, alignment, identification, tracking, and safe caching."""

    def __init__(
        self,
        models_dir: str,
        known_faces_dir: str,
        unknown_faces_dir: str,
        db_path: str,
        similarity_threshold: float = 0.40,
        ambiguity_margin: float = 0.07,
        det_score_threshold: float = 0.45,
        max_dynamic_per_person: int = 5,
        unknown_save_cooldown_sec: float = 5.0,
        max_unknown_files: int = 200,
        reembed_interval_frames: int = 4,
    ) -> None:
        self.models_dir = models_dir
        self.known_faces_dir = known_faces_dir
        self.unknown_faces_dir = unknown_faces_dir
        self.db_path = db_path
        self.similarity_threshold = float(similarity_threshold)
        self.ambiguity_margin = float(ambiguity_margin)
        self.det_score_threshold = float(det_score_threshold)
        self.max_dynamic_per_person = int(max_dynamic_per_person)
        self.unknown_save_cooldown_sec = float(unknown_save_cooldown_sec)
        self.max_unknown_files = int(max_unknown_files)
        self.reembed_interval_frames = max(1, int(reembed_interval_frames))

        self.detector: Optional[SCRFDDetector] = None
        self.embedder: Optional[ArcFaceEmbedder] = None
        self.backend_name: str = "uninitialized"
        self.cache_db: Optional[FaceEmbeddingCacheDB] = None

        self.person_templates: Dict[str, List[np.ndarray]] = {}
        self.person_centroids: Dict[str, np.ndarray] = {}
        self.dynamic_templates: Dict[str, List[np.ndarray]] = {}

        self._lock = threading.RLock()
        self._tracks: List[_FaceTrack] = []
        self._next_track_id = 1
        self._last_unknown_save_ts = 0.0
        self._saved_unknown_embs: List[np.ndarray] = []

    def load(self) -> None:
        det_path = os.path.join(self.models_dir, "face", "det_10g.onnx")
        rec_path = os.path.join(self.models_dir, "face", "w600k_r50.onnx")
        if not os.path.exists(det_path) or not os.path.exists(rec_path):
            raise FileNotFoundError(
                f"InsightFace ONNX models missing in {os.path.join(self.models_dir, 'face')}. "
                "Run vision_microservice/setup_assets.py first."
            )
        with self._lock:
            self.detector = SCRFDDetector(det_path)
            self.embedder = ArcFaceEmbedder(rec_path)
            self.backend_name = "SCRFD-10GF + ArcFace-R50 (ONNX CPU)"
            self.cache_db = FaceEmbeddingCacheDB(self.db_path)
            self.load_known_faces()
            self._saved_unknown_embs = self.cache_db.load_unknown_embeddings(
                ARCFACE_MODEL_ID, max_items=max(50, self.max_unknown_files)
            )

    def update_config(
        self,
        similarity_threshold: Optional[float] = None,
        legacy_tolerance: Optional[float] = None,
    ) -> None:
        with self._lock:
            if similarity_threshold is not None:
                self.similarity_threshold = float(np.clip(similarity_threshold, 0.25, 0.70))
            elif legacy_tolerance is not None:
                # Map dlib-style 0.40 (strict)..0.75 (lenient) to ArcFace 0.50..0.30
                tol = float(np.clip(legacy_tolerance, 0.40, 0.75))
                mapped = 0.50 - ((tol - 0.40) / 0.35) * 0.20
                self.similarity_threshold = float(np.clip(mapped, 0.28, 0.55))

    def reset_tracking(self) -> None:
        with self._lock:
            self._tracks.clear()
            self._next_track_id = 1

    def _encode_enrollment_image(self, img_path: str) -> Optional[np.ndarray]:
        if self.detector is None or self.embedder is None:
            return None
        bgr = _load_image_exif_bgr(img_path, max_dim=1280)
        dets, kpss = self.detector.detect(bgr, score_threshold=0.40, target_width=640)
        src_img = bgr
        if len(dets) == 0:
            # Retry with neutral padding in case the reference image is a tight crop
            padded = cv2.copyMakeBorder(
                bgr, 120, 120, 120, 120, cv2.BORDER_CONSTANT, value=(128, 128, 128)
            )
            dets, kpss = self.detector.detect(
                padded, score_threshold=0.25, target_width=640
            )
            src_img = padded
        if len(dets) == 0:
            return None

        # Choose largest-area high-score face instead of blind index 0
        areas = np.maximum(1.0, (dets[:, 2] - dets[:, 0]) * (dets[:, 3] - dets[:, 1]))
        best_idx = int(np.argmax(areas * dets[:, 4]))
        mat = estimate_arcface_affine(kpss[best_idx])
        if mat is None:
            return None
        aligned = cv2.warpAffine(src_img, mat, (112, 112), borderValue=0.0)
        return self.embedder.embed_aligned(aligned, flip_tta=True)

    def load_known_faces(self) -> Tuple[int, int]:
        """Load enrolled faces from known_faces/ using SQLite SHA-256 embedding cache."""
        with self._lock:
            self.person_templates.clear()
            self.person_centroids.clear()
            self.dynamic_templates.clear()
            os.makedirs(self.known_faces_dir, exist_ok=True)

            valid_paths: set[str] = set()
            valid_exts = (".png", ".jpg", ".jpeg", ".webp")

            def _process_file(filepath: str, person_name: str) -> bool:
                abs_path = os.path.abspath(filepath)
                valid_paths.add(abs_path)
                sha = _file_sha256(abs_path)
                emb = (
                    self.cache_db.get_embedding(abs_path, person_name, sha, ARCFACE_MODEL_ID)
                    if self.cache_db
                    else None
                )
                if emb is None:
                    emb = self._encode_enrollment_image(abs_path)
                    if emb is None:
                        return False
                    if self.cache_db:
                        self.cache_db.put_embedding(
                            abs_path, person_name, sha, ARCFACE_MODEL_ID, emb
                        )
                self.person_templates.setdefault(person_name, []).append(emb)
                return True

            for entry in sorted(os.listdir(self.known_faces_dir)):
                entry_path = os.path.join(self.known_faces_dir, entry)
                if os.path.isdir(entry_path):
                    loaded = 0
                    for fname in sorted(os.listdir(entry_path)):
                        if fname.lower().endswith(valid_exts):
                            if _process_file(os.path.join(entry_path, fname), entry):
                                loaded += 1
                            else:
                                print(f"  -> Warning: No usable face found in {entry}/{fname}")
                    if loaded > 0:
                        print(f"  -> Learned face: {entry} ({loaded} reference image{'s' if loaded > 1 else ''})")
                elif entry.lower().endswith(valid_exts):
                    name = os.path.splitext(entry)[0]
                    if _process_file(entry_path, name):
                        print(f"  -> Learned face: {name} (1 reference image)")
                    else:
                        print(f"  -> Warning: No usable face found in {entry}")

            if self.cache_db:
                self.cache_db.prune_missing(valid_paths, ARCFACE_MODEL_ID)

            for person_name, embs in self.person_templates.items():
                centroid = np.mean(np.stack(embs, axis=0), axis=0).astype(np.float32)
                norm = float(np.linalg.norm(centroid))
                if norm > 0.0:
                    self.person_centroids[person_name] = centroid / norm

            self.reset_tracking()
            total_embs = sum(len(v) for v in self.person_templates.values())
            print(
                f"[Dhatri Vision] Loaded {total_embs} ArcFace templates for "
                f"{len(self.person_templates)} known {'person' if len(self.person_templates) == 1 else 'people'}."
            )
            return len(self.person_templates), total_embs

    def _ensure_person_dir(self, person_name: str) -> str:
        """Return known_faces/<person_name>, migrating any legacy top-level image cleanly."""
        os.makedirs(self.known_faces_dir, exist_ok=True)
        person_dir = os.path.join(self.known_faces_dir, person_name)
        os.makedirs(person_dir, exist_ok=True)
        valid_exts = (".png", ".jpg", ".jpeg", ".webp")
        for ext in valid_exts:
            legacy_file = os.path.join(self.known_faces_dir, f"{person_name}{ext}")
            if os.path.isfile(legacy_file):
                dest = os.path.join(person_dir, os.path.basename(legacy_file))
                if not os.path.exists(dest):
                    shutil.move(legacy_file, dest)
        return person_dir

    @staticmethod
    def _crop_enrollment_face(
        bgr_frame: np.ndarray, box: Tuple[int, int, int, int]
    ) -> np.ndarray:
        """Crop a generous portrait region around *box* so group frames keep only the target face."""
        h, w = bgr_frame.shape[:2]
        x1, y1, x2, y2 = box
        fw = max(1, x2 - x1)
        fh = max(1, y2 - y1)
        pad_x = int(max(fw * 1.0, (240 - fw) * 0.5))
        pad_y = int(max(fh * 1.0, (240 - fh) * 0.5))
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(w, x2 + pad_x)
        cy2 = min(h, y2 + pad_y)
        return bgr_frame[cy1:cy2, cx1:cx2]

    def inspect_bgr_for_enrollment(
        self, bgr_frame: np.ndarray, compute_embedding: bool = False
    ) -> FaceInspectionResult:
        """Detect best face in a BGR frame and evaluate lighting/sharpness/pose for enrollment."""
        if self.detector is None or bgr_frame is None or bgr_frame.size == 0:
            return FaceInspectionResult(
                face_count=0,
                best_box=None,
                best_kps=None,
                det_score=0.0,
                acceptable=False,
                high_quality=False,
                sharpness=0.0,
                status_text="No image available",
            )

        with self._lock:
            dets, kpss = self.detector.detect(
                bgr_frame, score_threshold=0.40, target_width=640
            )
            pad = 0
            src_img = bgr_frame
            if len(dets) == 0:
                pad = 120
                src_img = cv2.copyMakeBorder(
                    bgr_frame, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(128, 128, 128)
                )
                dets, kpss = self.detector.detect(
                    src_img, score_threshold=0.28, target_width=640
                )

            if len(dets) == 0:
                return FaceInspectionResult(
                    face_count=0,
                    best_box=None,
                    best_kps=None,
                    det_score=0.0,
                    acceptable=False,
                    high_quality=False,
                    sharpness=0.0,
                    status_text="No face detected — face the camera cleanly",
                )

            areas = np.maximum(1.0, (dets[:, 2] - dets[:, 0]) * (dets[:, 3] - dets[:, 1]))
            best_idx = int(np.argmax(areas * dets[:, 4]))
            det = dets[best_idx]
            kps_src = kpss[best_idx]
            h, w = bgr_frame.shape[:2]
            bx1 = max(0, min(w, int(round(det[0])) - pad))
            by1 = max(0, min(h, int(round(det[1])) - pad))
            bx2 = max(0, min(w, int(round(det[2])) - pad))
            by2 = max(0, min(h, int(round(det[3])) - pad))
            box = (bx1, by1, bx2, by2)
            kps_orig = kps_src.copy()
            kps_orig[:, 0] -= pad
            kps_orig[:, 1] -= pad

            acceptable, high_quality, sharpness = assess_face_quality(
                bgr_frame, box, kps_orig, min_size=40, min_sharpness=40.0
            )
            emb: Optional[np.ndarray] = None
            if compute_embedding and self.embedder is not None:
                mat = estimate_arcface_affine(kps_src)
                if mat is not None:
                    aligned = cv2.warpAffine(src_img, mat, (112, 112), borderValue=0.0)
                    emb = self.embedder.embed_aligned(aligned, flip_tta=True)

        count = int(len(dets))
        prefix = f"{count} faces — using main face" if count > 1 else "Face locked"
        if high_quality:
            status = f"Ready ({prefix}, sharp={sharpness:.0f})"
        elif acceptable:
            status = f"Usable ({prefix}, sharp={sharpness:.0f}) — face forward for best angle"
        else:
            status = f"Soft/small crop (sharp={sharpness:.0f}) — move closer or hold steady"

        return FaceInspectionResult(
            face_count=count,
            best_box=box,
            best_kps=kps_orig,
            det_score=float(det[4]),
            acceptable=acceptable,
            high_quality=high_quality,
            sharpness=sharpness,
            status_text=status,
            embedding=emb,
        )

    def enroll_bgr(
        self,
        person_name: str,
        bgr_frame: np.ndarray,
        source_tag: str = "cam",
        require_sharp: bool = True,
    ) -> Tuple[str, FaceInspectionResult]:
        """Validate, crop, save, and immediately activate a face image for *person_name*."""
        clean_name = sanitize_person_name(person_name)
        info = self.inspect_bgr_for_enrollment(bgr_frame, compute_embedding=True)
        if info.face_count == 0 or info.best_box is None or info.embedding is None:
            raise ValueError("No usable face detected in image.")
        if require_sharp and not info.acceptable:
            raise ValueError(
                f"Face crop too blurry or small (sharpness={info.sharpness:.0f}). "
                "Move closer and hold steady."
            )

        crop = self._crop_enrollment_face(bgr_frame, info.best_box)
        person_dir = self._ensure_person_dir(clean_name)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out_path = os.path.join(person_dir, f"enroll_{ts}_{source_tag}.jpg")
        _safe_write_jpg(out_path, crop)

        # Guarantee the saved crop encodes identically on disk; fall back to full frame if needed
        verify_emb = self._encode_enrollment_image(out_path)
        if verify_emb is None:
            _safe_write_jpg(out_path, bgr_frame)
            verify_emb = self._encode_enrollment_image(out_path)
            if verify_emb is None:
                os.remove(out_path)
                raise ValueError("Could not align face landmarks after cropping.")

        if self.cache_db is not None:
            self.cache_db.put_embedding(
                os.path.abspath(out_path),
                clean_name,
                _file_sha256(out_path),
                ARCFACE_MODEL_ID,
                verify_emb,
            )
        self.load_known_faces()
        return out_path, info

    def enroll_image_file(
        self, person_name: str, image_path: str
    ) -> Tuple[str, FaceInspectionResult]:
        """Load an image file (EXIF/Unicode-safe), validate face, and enroll it."""
        bgr = _load_image_exif_bgr(image_path, max_dim=1280)
        return self.enroll_bgr(person_name, bgr, source_tag="import", require_sharp=False)

    def promote_unknown_files(
        self, person_name: str, filepaths: Sequence[str]
    ) -> Tuple[List[str], List[Tuple[str, str]]]:
        """Enroll selected captures from unknown_faces/ under *person_name* and clean inbox."""
        clean_name = sanitize_person_name(person_name)
        promoted: List[str] = []
        failures: List[Tuple[str, str]] = []
        removed_unknown: List[str] = []

        for src in filepaths:
            if not os.path.isfile(src):
                failures.append((src, "File no longer exists"))
                continue
            try:
                bgr = _load_image_exif_bgr(src, max_dim=1280)
                info = self.inspect_bgr_for_enrollment(bgr, compute_embedding=True)
                if info.face_count == 0 or info.embedding is None:
                    failures.append((src, "No usable face detected in capture"))
                    continue
                person_dir = self._ensure_person_dir(clean_name)
                dest_name = f"promoted_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
                dest_path = os.path.join(person_dir, dest_name)
                _safe_write_jpg(dest_path, bgr)
                if self.cache_db is not None:
                    self.cache_db.put_embedding(
                        os.path.abspath(dest_path),
                        clean_name,
                        _file_sha256(dest_path),
                        ARCFACE_MODEL_ID,
                        info.embedding,
                    )
                if _is_within_dir(src, self.unknown_faces_dir):
                    os.remove(src)
                    removed_unknown.append(src)
                promoted.append(dest_path)
            except Exception as exc:
                failures.append((src, str(exc)))

        if removed_unknown and self.cache_db is not None:
            self.cache_db.delete_unknown_embeddings(removed_unknown)
            self._saved_unknown_embs = self.cache_db.load_unknown_embeddings(
                ARCFACE_MODEL_ID, max_items=max(50, self.max_unknown_files)
            )
        if promoted:
            self.load_known_faces()
        return promoted, failures

    def delete_unknown_files(self, filepaths: Sequence[str]) -> int:
        """Delete selected unknown_faces/ captures and remove their DB cache rows."""
        deleted_paths: List[str] = []
        with self._lock:
            for path in filepaths:
                if _is_within_dir(path, self.unknown_faces_dir) and os.path.isfile(path):
                    os.remove(path)
                    deleted_paths.append(path)
            if deleted_paths and self.cache_db is not None:
                self.cache_db.delete_unknown_embeddings(deleted_paths)
                self._saved_unknown_embs = self.cache_db.load_unknown_embeddings(
                    ARCFACE_MODEL_ID, max_items=max(50, self.max_unknown_files)
                )
        return len(deleted_paths)

    def list_enrolled_people(self) -> List[Dict[str, Any]]:
        """List every enrolled person and their reference image paths cleanly."""
        os.makedirs(self.known_faces_dir, exist_ok=True)
        valid_exts = (".png", ".jpg", ".jpeg", ".webp")
        people_files: Dict[str, List[str]] = {}

        for entry in sorted(os.listdir(self.known_faces_dir)):
            entry_path = os.path.join(self.known_faces_dir, entry)
            if os.path.isdir(entry_path):
                imgs = [
                    os.path.join(entry_path, f)
                    for f in sorted(os.listdir(entry_path))
                    if f.lower().endswith(valid_exts)
                ]
                if imgs:
                    people_files.setdefault(entry, []).extend(imgs)
            elif entry.lower().endswith(valid_exts):
                name = os.path.splitext(entry)[0]
                people_files.setdefault(name, []).append(entry_path)

        return [
            {
                "name": name,
                "count": len(files),
                "templates": len(self.person_templates.get(name, [])),
                "files": files,
            }
            for name, files in sorted(people_files.items(), key=lambda kv: kv[0].lower())
        ]

    def list_unknown_captures(self, limit: int = 60) -> List[str]:
        """Return newest-first image paths stored in unknown_faces/."""
        if not os.path.isdir(self.unknown_faces_dir):
            return []
        valid_exts = (".png", ".jpg", ".jpeg", ".webp")
        files = [
            os.path.join(self.unknown_faces_dir, f)
            for f in os.listdir(self.unknown_faces_dir)
            if f.lower().endswith(valid_exts)
        ]
        files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return files[: max(1, int(limit))]

    def delete_enrolled_photo(self, person_name: str, filepath: str) -> Tuple[int, int]:
        """Delete one enrolled image safely and refresh face templates."""
        with self._lock:
            if not _is_within_dir(filepath, self.known_faces_dir):
                raise ValueError("Refusing to delete file outside known_faces directory.")
            if os.path.isfile(filepath):
                os.remove(filepath)
            person_dir = os.path.join(self.known_faces_dir, person_name)
            if os.path.isdir(person_dir) and not os.listdir(person_dir):
                os.rmdir(person_dir)
            return self.load_known_faces()

    def delete_enrolled_person(self, person_name: str) -> Tuple[int, int]:
        """Remove an entire enrolled person cleanly from known_faces/ and cache."""
        clean_name = sanitize_person_name(person_name)
        with self._lock:
            person_dir = os.path.join(self.known_faces_dir, clean_name)
            if _is_within_dir(person_dir, self.known_faces_dir) and os.path.isdir(person_dir):
                shutil.rmtree(person_dir)
            for ext in (".png", ".jpg", ".jpeg", ".webp"):
                single_file = os.path.join(self.known_faces_dir, f"{clean_name}{ext}")
                if _is_within_dir(single_file, self.known_faces_dir) and os.path.isfile(single_file):
                    os.remove(single_file)
            return self.load_known_faces()

    def match_embedding(self, embedding: np.ndarray) -> Tuple[str, float, int]:
        """Match normalized 512-d embedding against enrolled people with margin check."""
        if not self.person_templates:
            return "Unknown", 0.0, 0

        person_scores: List[Tuple[str, float]] = []
        for name, static_list in self.person_templates.items():
            all_refs = static_list + self.dynamic_templates.get(name, [])
            max_tpl = max(float(np.dot(embedding, ref)) for ref in all_refs)
            centroid = self.person_centroids.get(name)
            cent_sim = float(np.dot(embedding, centroid)) if centroid is not None else max_tpl
            blended = max(cent_sim, 0.70 * max_tpl + 0.30 * cent_sim)
            person_scores.append((name, blended))

        person_scores.sort(key=lambda item: item[1], reverse=True)
        best_name, best_score = person_scores[0]

        if best_score < self.similarity_threshold:
            return "Unknown", best_score, similarity_to_confidence(best_score, self.similarity_threshold)

        if len(person_scores) >= 2:
            second_score = person_scores[1][1]
            if (best_score - second_score) < self.ambiguity_margin:
                return "Unknown", best_score, similarity_to_confidence(best_score, self.similarity_threshold)

        return (
            best_name,
            best_score,
            similarity_to_confidence(best_score, self.similarity_threshold),
        )

    def _maybe_cache_dynamic(self, name: str, embedding: np.ndarray, score: float, high_quality: bool) -> None:
        if not high_quality or name == "Unknown":
            return
        strict_learn_thresh = max(0.60, self.similarity_threshold + 0.20)
        if score < strict_learn_thresh:
            return
        existing = self.person_templates.get(name, []) + self.dynamic_templates.get(name, [])
        if existing:
            max_existing_sim = max(float(np.dot(embedding, ref)) for ref in existing)
            # Only cache meaningfully novel angles/lighting (avoid 5 identical frames)
            if max_existing_sim >= 0.92:
                return
        dyn = self.dynamic_templates.setdefault(name, [])
        dyn.append(embedding)
        if len(dyn) > self.max_dynamic_per_person:
            dyn.pop(0)

    def _maybe_save_unknown(
        self,
        raw_frame: np.ndarray,
        box: Tuple[int, int, int, int],
        embedding: np.ndarray,
        acceptable_quality: bool,
    ) -> None:
        if not acceptable_quality:
            return
        now = time.time()
        if (now - self._last_unknown_save_ts) < self.unknown_save_cooldown_sec:
            return
        if self._saved_unknown_embs:
            if max(float(np.dot(embedding, prev)) for prev in self._saved_unknown_embs) >= 0.65:
                return

        os.makedirs(self.unknown_faces_dir, exist_ok=True)
        existing_files = [
            f for f in os.listdir(self.unknown_faces_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        if len(existing_files) >= self.max_unknown_files:
            return

        h, w = raw_frame.shape[:2]
        x1, y1, x2, y2 = box
        pad_x = int(0.35 * max(1, x2 - x1))
        pad_y = int(0.35 * max(1, y2 - y1))
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_y)
        cx2 = min(w, x2 + pad_x)
        cy2 = min(h, y2 + pad_y)
        crop = raw_frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return

        from datetime import datetime

        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out_path = os.path.join(self.unknown_faces_dir, f"unknown_{ts_str}.jpg")
        cv2.imwrite(out_path, crop)
        if self.cache_db is not None:
            self.cache_db.put_unknown_embedding(out_path, ARCFACE_MODEL_ID, embedding)
        self._last_unknown_save_ts = now
        self._saved_unknown_embs.append(embedding)
        cap = max(50, self.max_unknown_files)
        if len(self._saved_unknown_embs) > cap:
            self._saved_unknown_embs.pop(0)

    def _detect_with_person_roi_fallback(
        self,
        inference_bgr: np.ndarray,
        person_boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run SCRFD on full frame, falling back to upper-person ROI crops for distant faces."""
        assert self.detector is not None
        dets, kpss = self.detector.detect(
            inference_bgr, score_threshold=self.det_score_threshold, target_width=640
        )
        if len(dets) > 0 or not person_boxes:
            return dets, kpss

        h, w = inference_bgr.shape[:2]
        # Sort person boxes largest-first and inspect at most top 2 ROIs
        sorted_boxes = sorted(
            person_boxes,
            key=lambda b: max(0, b[2] - b[0]) * max(0, b[3] - b[1]),
            reverse=True,
        )[:2]

        all_dets = []
        all_kpss = []
        for px1, py1, px2, py2 in sorted_boxes:
            pw, ph = px2 - px1, py2 - py1
            if pw < 70 or ph < 70:
                continue
            rx1 = max(0, int(px1 - 0.08 * pw))
            ry1 = max(0, int(py1 - 0.08 * ph))
            rx2 = min(w, int(px2 + 0.08 * pw))
            # Focus on upper 65% of person box where head/face resides
            ry2 = min(h, int(py1 + 0.65 * ph))
            if (rx2 - rx1) < 48 or (ry2 - ry1) < 48:
                continue
            roi = inference_bgr[ry1:ry2, rx1:rx2]
            r_dets, r_kpss = self.detector.detect(
                roi, score_threshold=max(0.35, self.det_score_threshold - 0.05), target_width=480
            )
            if len(r_dets) == 0:
                continue
            r_dets = r_dets.copy()
            r_kpss = r_kpss.copy()
            r_dets[:, [0, 2]] += rx1
            r_dets[:, [1, 3]] += ry1
            r_kpss[:, :, 0] += rx1
            r_kpss[:, :, 1] += ry1
            all_dets.append(r_dets)
            all_kpss.append(r_kpss)

        if not all_dets:
            return dets, kpss
        return np.vstack(all_dets), np.vstack(all_kpss)

    def process_frame(
        self,
        inference_bgr: np.ndarray,
        raw_bgr: Optional[np.ndarray] = None,
        person_boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    ) -> List[FaceRecognitionResult]:
        """Detect, align, recognize, and temporally stabilize faces in a frame."""
        with self._lock:
            return self._process_frame_locked(inference_bgr, raw_bgr, person_boxes)

    def _process_frame_locked(
        self,
        inference_bgr: np.ndarray,
        raw_bgr: Optional[np.ndarray] = None,
        person_boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    ) -> List[FaceRecognitionResult]:
        if self.detector is None or self.embedder is None or inference_bgr is None:
            return []

        save_src = raw_bgr if raw_bgr is not None else inference_bgr
        h, w = inference_bgr.shape[:2]
        dets, kpss = self._detect_with_person_roi_fallback(
            inference_bgr, person_boxes=person_boxes
        )

        if len(dets) == 0:
            self._age_unmatched_tracks(set())
            return []

        results: List[FaceRecognitionResult] = []
        matched_track_ids: set[int] = set()

        for det, kps in zip(dets, kpss):
            x1 = max(0, int(round(det[0])))
            y1 = max(0, int(round(det[1])))
            x2 = min(w, int(round(det[2])))
            y2 = min(h, int(round(det[3])))
            det_score = float(det[4])
            if (x2 - x1) < 24 or (y2 - y1) < 24:
                continue

            box = (x1, y1, x2, y2)
            acceptable_q, high_q, _ = assess_face_quality(inference_bgr, box, kps)

            # Match to existing face track for embedding reuse & temporal vote smoothing
            best_track: Optional[_FaceTrack] = None
            best_iou = 0.0
            for trk in self._tracks:
                if trk.track_id in matched_track_ids:
                    continue
                iou_val = _iou(trk.box, box)
                if iou_val >= 0.45 and iou_val > best_iou:
                    best_iou = iou_val
                    best_track = trk

            reuse_cached = (
                best_track is not None
                and best_track.is_known
                and best_track.embedding is not None
                and best_iou >= 0.70
                and best_track.frames_since_embed < self.reembed_interval_frames
            )

            if reuse_cached and best_track is not None:
                best_track.frames_since_embed += 1
                best_track.box = box
                best_track.misses = 0
                matched_track_ids.add(best_track.track_id)
                results.append(
                    FaceRecognitionResult(
                        box=box,
                        det_score=det_score,
                        name=best_track.name,
                        similarity=best_track.similarity,
                        confidence=best_track.confidence,
                        is_known=best_track.is_known,
                        is_good_quality=acceptable_q,
                    )
                )
                continue

            mat = estimate_arcface_affine(kps)
            if mat is None:
                continue
            aligned = cv2.warpAffine(inference_bgr, mat, (112, 112), borderValue=0.0)
            embedding = self.embedder.embed_aligned(aligned, flip_tta=False)
            raw_name, raw_sim, raw_conf = self.match_embedding(embedding)

            if best_track is None:
                best_track = _FaceTrack(track_id=self._next_track_id, box=box)
                self._next_track_id += 1
                self._tracks.append(best_track)

            matched_track_ids.add(best_track.track_id)
            best_track.box = box
            best_track.embedding = embedding
            best_track.frames_since_embed = 0
            best_track.misses = 0
            best_track.recent_votes.append((raw_name, raw_sim))
            if len(best_track.recent_votes) > 3:
                best_track.recent_votes.pop(0)

            # Temporal identity smoothing: avoid single-frame flicker to Unknown
            final_name = raw_name
            final_sim = raw_sim
            final_conf = raw_conf
            if raw_name == "Unknown" and len(best_track.recent_votes) >= 2:
                known_votes = [v for v in best_track.recent_votes if v[0] != "Unknown"]
                if len(known_votes) >= 2:
                    # Majority known identity holds across 1 motion-blurred frame
                    counts: Dict[str, int] = {}
                    for v_name, _ in known_votes:
                        counts[v_name] = counts.get(v_name, 0) + 1
                    top_name = max(counts, key=lambda k: counts[k])
                    if counts[top_name] >= 2:
                        top_sims = [s for n, s in known_votes if n == top_name]
                        final_name = top_name
                        final_sim = float(np.mean(top_sims))
                        final_conf = similarity_to_confidence(
                            final_sim, self.similarity_threshold
                        )

            best_track.name = final_name
            best_track.similarity = final_sim
            best_track.confidence = final_conf
            best_track.is_known = final_name != "Unknown"

            if best_track.is_known:
                self._maybe_cache_dynamic(final_name, embedding, final_sim, high_q)
            else:
                self._maybe_save_unknown(save_src, box, embedding, acceptable_q)

            results.append(
                FaceRecognitionResult(
                    box=box,
                    det_score=det_score,
                    name=final_name,
                    similarity=final_sim,
                    confidence=final_conf,
                    is_known=best_track.is_known,
                    is_good_quality=acceptable_q,
                )
            )

        self._age_unmatched_tracks(matched_track_ids)
        return results

    def _age_unmatched_tracks(self, matched_ids: set[int]) -> None:
        surviving = []
        for trk in self._tracks:
            if trk.track_id not in matched_ids:
                trk.misses += 1
            if trk.misses <= 2:
                surviving.append(trk)
        self._tracks = surviving
