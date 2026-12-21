"""High-precision face detection, Umeyama alignment, recognition, FIQA, pose, and liveness."""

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

from vision_microservice.face_backends import (
    FACE_MODEL_REGISTRY,
    EDifFIQAQuality,
    FaceModelSpec,
    HeadPoseEstimator,
    MiniFASNetLiveness,
    ONNXFaceEmbedder,
    classify_pose_bucket,
    create_onnx_session,
    resolve_face_model_spec,
)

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

_VALID_EXTS = (".png", ".jpg", ".jpeg", ".webp")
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


def similarity_to_confidence(
    similarity: float, threshold: float = 0.40, high_conf: float = 0.78
) -> int:
    """Smooth, cliff-free mapping from cosine similarity to 0..100%."""
    sim = float(np.clip(similarity, -1.0, 1.0))
    thr = float(np.clip(threshold, 0.10, 0.90))
    hi = max(thr + 0.15, float(high_conf))
    if sim >= thr:
        norm = min(1.0, (sim - thr) / (hi - thr))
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


def _normalize_vec(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 0.0 else arr


def estimate_arcface_affine(kps: np.ndarray) -> Optional[np.ndarray]:
    """Compute exact closed-form 5-point Umeyama similarity transform to 112x112."""
    src = np.asarray(kps, dtype=np.float64).reshape(5, 2)
    dst = ARCFACE_DST.astype(np.float64)
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean

    src_var = float(np.sum(src_c ** 2) / 5.0)
    if src_var > 1e-8:
        cov = (dst_c.T @ src_c) / 5.0
        u_mat, s_vals, vt_mat = np.linalg.svd(cov)
        d = np.ones(2, dtype=np.float64)
        if np.linalg.det(u_mat) * np.linalg.det(vt_mat) < 0.0:
            d[1] = -1.0
        rot = u_mat @ np.diag(d) @ vt_mat
        scale = float(np.sum(s_vals * d) / src_var)
        if scale > 1e-6 and np.isfinite(scale):
            trans = dst_mean - scale * (rot @ src_mean)
            mat = np.zeros((2, 3), dtype=np.float32)
            mat[:, :2] = scale * rot
            mat[:, 2] = trans
            return mat

    mat_fb, _ = cv2.estimateAffinePartial2D(src.astype(np.float32), ARCFACE_DST)
    return mat_fb


def warp_aligned_face(
    src_img: np.ndarray, mat: np.ndarray, output_size: int = 112
) -> np.ndarray:
    """Warp face crop to aligned square using scale-appropriate interpolation."""
    scale = float(np.hypot(mat[0, 0], mat[1, 0]))
    if scale < 0.85:
        interp = cv2.INTER_AREA
    elif scale > 1.25:
        interp = cv2.INTER_CUBIC
    else:
        interp = cv2.INTER_LINEAR
    return cv2.warpAffine(
        src_img,
        mat,
        (output_size, output_size),
        flags=interp,
        borderValue=0.0,
    )


def _compute_landmark_pose_ok(kps: np.ndarray) -> bool:
    eye_a, eye_b = kps[0], kps[1]
    if eye_b[0] < eye_a[0]:
        eye_a, eye_b = eye_b, eye_a
    eye_dx = float(eye_b[0] - eye_a[0])
    eye_dy = abs(float(eye_b[1] - eye_a[1]))
    if eye_dx <= 8.0 or (eye_dy / eye_dx) >= 0.45:
        return False
    nose_ratio = float(kps[2, 0] - eye_a[0]) / eye_dx
    return 0.20 <= nose_ratio <= 0.80


def assess_face_quality(
    bgr_frame: np.ndarray,
    box: Tuple[int, int, int, int],
    kps: np.ndarray,
    min_size: int = 44,
    min_sharpness: float = 45.0,
) -> Tuple[bool, bool, float]:
    """Evaluate face crop sharpness, exposure, and frontalness."""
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
    max_side = max(fw, fh)
    if max_side > 160:
        scale = 160.0 / float(max_side)
        gray = cv2.resize(
            gray,
            (max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_lum = float(np.mean(gray))
    exposure_ok = 28.0 <= mean_lum <= 235.0
    is_frontal = _compute_landmark_pose_ok(np.asarray(kps, dtype=np.float32))

    acceptable = lap_var >= min_sharpness and exposure_ok and fw >= min_size and fh >= min_size
    high_quality = (
        lap_var >= max(60.0, min_sharpness * 1.25)
        and exposure_ok
        and fw >= 80
        and fh >= 80
        and is_frontal
    )
    return acceptable, high_quality, lap_var


def _build_diverse_subset(
    embeddings: Sequence[np.ndarray],
    qualities: Sequence[float],
    max_k: int = 4,
) -> List[np.ndarray]:
    """Select up to *max_k* diverse high-quality templates via greedy max-min distance."""
    if len(embeddings) <= max_k:
        return list(embeddings)
    # Start with highest-quality embedding
    selected_idx = [int(np.argmax(qualities))]
    remaining = [i for i in range(len(embeddings)) if i != selected_idx[0]]
    while len(selected_idx) < max_k and remaining:
        best_i = remaining[0]
        best_score = -1e9
        for cand in remaining:
            max_sim = max(float(np.dot(embeddings[cand], embeddings[s])) for s in selected_idx)
            # Combine diversity (1 - max_sim) with mild quality preference
            score = (1.0 - max_sim) + 0.15 * float(qualities[cand])
            if score > best_score:
                best_score = score
                best_i = cand
        selected_idx.append(best_i)
        remaining.remove(best_i)
    return [embeddings[i] for i in selected_idx]


def _dedup_weighted_centroid(
    embeddings: Sequence[np.ndarray],
    qualities: Sequence[float],
    dup_sim: float = 0.94,
) -> Optional[np.ndarray]:
    """Compute quality-weighted centroid discounting near-duplicate frame bursts."""
    if not embeddings:
        return None
    n = len(embeddings)
    weights = np.zeros(n, dtype=np.float32)
    for i in range(n):
        dup_count = sum(
            1 for j in range(n) if i == j or float(np.dot(embeddings[i], embeddings[j])) >= dup_sim
        )
        q_weight = max(0.25, float(qualities[i]))
        weights[i] = q_weight / float(dup_count)
    centroid = np.sum(np.stack(embeddings, axis=0) * weights[:, None], axis=0)
    return _normalize_vec(centroid)


def _cluster_embeddings(
    items: Sequence[Tuple[str, np.ndarray, float]],
    sim_threshold: float = 0.52,
) -> List[List[Tuple[str, np.ndarray, float]]]:
    """Greedy cosine clustering grouping unknown face captures by visitor identity."""
    clusters: List[List[Tuple[str, np.ndarray, float]]] = []
    centroids: List[np.ndarray] = []
    # Process sharpest first so cluster centroids anchor on clear frames
    for item in sorted(items, key=lambda x: x[2], reverse=True):
        _, vec, _ = item
        best_idx = -1
        best_sim = sim_threshold
        for ci, cent in enumerate(centroids):
            sim = float(np.dot(vec, cent))
            if sim >= best_sim:
                best_sim = sim
                best_idx = ci
        if best_idx >= 0:
            clusters[best_idx].append(item)
            mat = np.stack([x[1] for x in clusters[best_idx]], axis=0)
            centroids[best_idx] = _normalize_vec(np.mean(mat, axis=0))
        else:
            clusters.append([item])
            centroids.append(vec)
    return clusters


@dataclass
class FaceRecognitionResult:
    box: Tuple[int, int, int, int]
    det_score: float
    name: str
    similarity: float
    confidence: int
    is_known: bool
    is_good_quality: bool
    track_id: Optional[int] = None
    quality_score: float = 0.0
    pose_yaw: Optional[float] = None
    pose_pitch: Optional[float] = None
    pose_bucket: str = "frontal"
    is_live: bool = True
    liveness_score: float = 1.0
    is_ambiguous: bool = False
    unknown_cluster_id: Optional[int] = None
    model_id: str = ARCFACE_MODEL_ID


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
    fiqa_score: float = 0.0
    pose_yaw: Optional[float] = None
    pose_pitch: Optional[float] = None
    pose_roll: Optional[float] = None
    pose_bucket: str = "frontal"


@dataclass
class _UnknownEntry:
    filepath: str
    embedding: np.ndarray
    sharpness: float
    created_at: float


@dataclass
class _FaceTrack:
    track_id: int
    box: Tuple[int, int, int, int]
    name: str = "Unknown"
    similarity: float = 0.0
    confidence: int = 0
    is_known: bool = False
    embedding: Optional[np.ndarray] = None
    pooled_history: List[Tuple[np.ndarray, float]] = field(default_factory=list)
    frames_since_embed: int = 0
    recent_votes: List[Tuple[str, float]] = field(default_factory=list)
    misses: int = 0
    is_live: bool = True
    liveness_score: float = 1.0
    last_unknown_save_ts: float = 0.0
    unknown_cluster_id: Optional[int] = None
    pose_yaw: Optional[float] = None
    pose_pitch: Optional[float] = None
    pose_bucket: str = "frontal"
    quality_score: float = 0.0
    is_ambiguous: bool = False


class FaceEmbeddingCacheDB:
    """Thread-safe WAL SQLite cache supporting composite (filepath, model_id) keys."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self._db_lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        self._init_schema()

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
            conn = sqlite3.connect(self.db_path, timeout=5.0, check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            self._conn = conn
        return self._conn

    def close(self) -> None:
        with self._db_lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None

    def _init_schema(self) -> None:
        with self._db_lock:
            conn = self._get_conn()
            self._ensure_face_embeddings_table(conn)
            self._ensure_unknown_faces_table(conn)
            conn.commit()

    def _ensure_face_embeddings_table(self, conn: sqlite3.Connection) -> None:
        cols = conn.execute("PRAGMA table_info(face_embeddings_cache)").fetchall()
        pk_cols = [c[1] for c in sorted(cols, key=lambda r: r[5]) if c[5] > 0]
        if not cols:
            conn.execute(
                """
                CREATE TABLE face_embeddings_cache (
                    filepath TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    person_name TEXT NOT NULL,
                    file_sha256 TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    quality REAL NOT NULL DEFAULT 0.5,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (filepath, model_id)
                )
                """
            )
            return
        if pk_cols == ["filepath", "model_id"] and any(c[1] == "quality" for c in cols):
            return
        # Migrate legacy single-PK schema without losing cached rows
        conn.execute("ALTER TABLE face_embeddings_cache RENAME TO _face_embeddings_cache_old")
        conn.execute(
            """
            CREATE TABLE face_embeddings_cache (
                filepath TEXT NOT NULL,
                model_id TEXT NOT NULL,
                person_name TEXT NOT NULL,
                file_sha256 TEXT NOT NULL,
                embedding BLOB NOT NULL,
                quality REAL NOT NULL DEFAULT 0.5,
                updated_at REAL NOT NULL,
                PRIMARY KEY (filepath, model_id)
            )
            """
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO face_embeddings_cache
                (filepath, model_id, person_name, file_sha256, embedding, quality, updated_at)
            SELECT filepath, model_id, person_name, file_sha256, embedding, 0.5, updated_at
            FROM _face_embeddings_cache_old
            """
        )
        conn.execute("DROP TABLE _face_embeddings_cache_old")

    def _ensure_unknown_faces_table(self, conn: sqlite3.Connection) -> None:
        cols = conn.execute("PRAGMA table_info(unknown_faces_cache)").fetchall()
        pk_cols = [c[1] for c in sorted(cols, key=lambda r: r[5]) if c[5] > 0]
        if not cols:
            conn.execute(
                """
                CREATE TABLE unknown_faces_cache (
                    filepath TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    sharpness REAL NOT NULL DEFAULT 0.0,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (filepath, model_id)
                )
                """
            )
            return
        if pk_cols == ["filepath", "model_id"] and any(c[1] == "sharpness" for c in cols):
            return
        conn.execute("ALTER TABLE unknown_faces_cache RENAME TO _unknown_faces_cache_old")
        conn.execute(
            """
            CREATE TABLE unknown_faces_cache (
                filepath TEXT NOT NULL,
                model_id TEXT NOT NULL,
                embedding BLOB NOT NULL,
                sharpness REAL NOT NULL DEFAULT 0.0,
                created_at REAL NOT NULL,
                PRIMARY KEY (filepath, model_id)
            )
            """
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO unknown_faces_cache
                (filepath, model_id, embedding, sharpness, created_at)
            SELECT filepath, model_id, embedding, 0.0, created_at
            FROM _unknown_faces_cache_old
            """
        )
        conn.execute("DROP TABLE _unknown_faces_cache_old")

    def get_embedding(
        self, filepath: str, person_name: str, file_sha256: str, model_id: str
    ) -> Optional[np.ndarray]:
        res = self.get_embedding_with_quality(filepath, person_name, file_sha256, model_id)
        return res[0] if res is not None else None

    def get_embedding_with_quality(
        self, filepath: str, person_name: str, file_sha256: str, model_id: str
    ) -> Optional[Tuple[np.ndarray, float]]:
        with self._db_lock:
            row = self._get_conn().execute(
                """
                SELECT embedding, quality FROM face_embeddings_cache
                WHERE filepath = ? AND person_name = ? AND file_sha256 = ? AND model_id = ?
                """,
                (filepath, person_name, file_sha256, model_id),
            ).fetchone()
        if row is None:
            return None
        arr = np.frombuffer(row[0], dtype=np.float32).copy()
        norm = float(np.linalg.norm(arr))
        if norm <= 0.0:
            return None
        return arr / norm, float(row[1])

    def put_embedding(
        self,
        filepath: str,
        person_name: str,
        file_sha256: str,
        model_id: str,
        embedding: np.ndarray,
        quality: float = 0.5,
    ) -> None:
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        with self._db_lock:
            conn = self._get_conn()
            conn.execute(
                """
                INSERT INTO face_embeddings_cache
                    (filepath, model_id, person_name, file_sha256, embedding, quality, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(filepath, model_id) DO UPDATE SET
                    person_name = excluded.person_name,
                    file_sha256 = excluded.file_sha256,
                    embedding = excluded.embedding,
                    quality = excluded.quality,
                    updated_at = excluded.updated_at
                """,
                (filepath, model_id, person_name, file_sha256, vec.tobytes(), float(quality), time.time()),
            )
            conn.commit()

    def prune_missing(self, valid_paths: set[str], model_id: str) -> None:
        with self._db_lock:
            conn = self._get_conn()
            rows = conn.execute(
                "SELECT filepath FROM face_embeddings_cache WHERE model_id = ?",
                (model_id,),
            ).fetchall()
            stale = [(r[0], model_id) for r in rows if r[0] not in valid_paths]
            if stale:
                conn.executemany(
                    "DELETE FROM face_embeddings_cache WHERE filepath = ? AND model_id = ?",
                    stale,
                )
                conn.commit()

    def load_unknown_entries(
        self, model_id: str, max_items: int = 200
    ) -> List[_UnknownEntry]:
        with self._db_lock:
            conn = self._get_conn()
            rows = conn.execute(
                """
                SELECT filepath, embedding, sharpness, created_at FROM unknown_faces_cache
                WHERE model_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (model_id, max_items),
            ).fetchall()
            entries: List[_UnknownEntry] = []
            missing: List[Tuple[str, str]] = []
            for fpath, blob, sharpness, created_at in rows:
                if os.path.exists(fpath):
                    arr = np.frombuffer(blob, dtype=np.float32).copy()
                    norm = float(np.linalg.norm(arr))
                    if norm > 0.0:
                        entries.append(
                            _UnknownEntry(
                                filepath=fpath,
                                embedding=arr / norm,
                                sharpness=float(sharpness or 0.0),
                                created_at=float(created_at or 0.0),
                            )
                        )
                else:
                    missing.append((fpath, model_id))
            if missing:
                conn.executemany(
                    "DELETE FROM unknown_faces_cache WHERE filepath = ? AND model_id = ?",
                    missing,
                )
                conn.commit()
            return entries

    def load_unknown_embeddings(
        self, model_id: str, max_items: int = 200
    ) -> List[np.ndarray]:
        return [e.embedding for e in self.load_unknown_entries(model_id, max_items=max_items)]

    def put_unknown_embedding(
        self,
        filepath: str,
        model_id: str,
        embedding: np.ndarray,
        sharpness: float = 0.0,
    ) -> None:
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        with self._db_lock:
            conn = self._get_conn()
            conn.execute(
                """
                INSERT INTO unknown_faces_cache (filepath, model_id, embedding, sharpness, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(filepath, model_id) DO UPDATE SET
                    embedding = excluded.embedding,
                    sharpness = excluded.sharpness,
                    created_at = excluded.created_at
                """,
                (os.path.abspath(filepath), model_id, vec.tobytes(), float(sharpness), time.time()),
            )
            conn.commit()

    def delete_unknown_embeddings(self, filepaths: Sequence[str]) -> None:
        targets = []
        for p in filepaths:
            targets.append((os.path.abspath(p),))
            targets.append((p,))
        if not targets:
            return
        with self._db_lock:
            conn = self._get_conn()
            conn.executemany(
                "DELETE FROM unknown_faces_cache WHERE filepath = ?", targets
            )
            conn.commit()


class SCRFDDetector:
    """ONNXRuntime SCRFD-10GF / SCRFD-34GF face & 5-landmark detector."""

    def __init__(
        self,
        model_path: str,
        nms_threshold: float = 0.40,
        preferred_provider: str = "auto",
        intra_threads: Optional[int] = None,
    ) -> None:
        self.model_path = model_path
        self.session, self.active_provider = create_onnx_session(
            model_path,
            preferred_provider=preferred_provider,
            intra_threads=intra_threads,
        )
        in_cfg = self.session.get_inputs()[0]
        self.input_name = in_cfg.name
        shape = in_cfg.shape
        fixed_h = shape[2] if len(shape) >= 4 and isinstance(shape[2], int) else None
        fixed_w = shape[3] if len(shape) >= 4 and isinstance(shape[3], int) else None
        self.fixed_hw: Optional[Tuple[int, int]] = (
            (fixed_h, fixed_w) if (fixed_h and fixed_w) else None
        )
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

    def _decode_outputs(
        self,
        outs: Sequence[np.ndarray],
        ih: int,
        iw: int,
        det_scale: float,
        score_threshold: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        strides = (8, 16, 32)
        fmc = 3
        scores_list, bboxes_list, kpss_list = [], [], []
        for idx, stride in enumerate(strides):
            scores = outs[idx].reshape(-1)
            bbox_preds = outs[idx + fmc] * stride
            kps_preds = outs[idx + fmc * 2] * stride
            anchors = self._get_anchors(ih // stride, iw // stride, stride)
            if len(scores) != len(anchors):
                continue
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
        return self._nms_merge(
            np.concatenate(scores_list),
            np.concatenate(bboxes_list, axis=0),
            np.concatenate(kpss_list, axis=0),
            score_threshold,
        )

    def _nms_merge(
        self,
        scores: np.ndarray,
        bboxes: np.ndarray,
        kpss: np.ndarray,
        score_threshold: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        order = scores.argsort()[::-1]
        scores, bboxes, kpss = scores[order], bboxes[order], kpss[order]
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
        return np.hstack([bboxes[keep_idx], scores[keep_idx, None]]), kpss[keep_idx]

    def detect(
        self,
        bgr_frame: np.ndarray,
        score_threshold: float = 0.45,
        target_width: int = 640,
    ) -> Tuple[np.ndarray, np.ndarray]:
        h, w = bgr_frame.shape[:2]
        if h == 0 or w == 0:
            return np.zeros((0, 5), dtype=np.float32), np.zeros((0, 5, 2), dtype=np.float32)

        if self.fixed_hw is not None:
            ih, iw = self.fixed_hw
        else:
            iw = target_width
            ih = int(np.clip(np.ceil((iw * (h / float(w))) / 32.0) * 32, 320, 640))
        im_ratio = h / float(w)
        if im_ratio > (ih / float(iw)):
            new_h, new_w = ih, max(1, int(round(ih / im_ratio)))
        else:
            new_w, new_h = iw, max(1, int(round(iw * im_ratio)))

        det_scale = float(new_h) / float(h)
        interp = cv2.INTER_AREA if det_scale < 1.0 else cv2.INTER_LINEAR
        det_img = np.zeros((ih, iw, 3), dtype=np.uint8)
        det_img[:new_h, :new_w, :] = cv2.resize(bgr_frame, (new_w, new_h), interpolation=interp)

        blob = cv2.dnn.blobFromImage(
            det_img, 1.0 / 128.0, (iw, ih), (127.5, 127.5, 127.5), swapRB=True
        )
        outs = self.session.run(None, {self.input_name: blob})
        return self._decode_outputs(outs, ih, iw, det_scale, score_threshold)


class ArcFaceEmbedder(ONNXFaceEmbedder):
    """Backward-compatible wrapper around ONNXFaceEmbedder for ArcFace ResNet-50."""

    def __init__(self, model_path: str) -> None:
        super().__init__(
            model_path=model_path,
            spec=FACE_MODEL_REGISTRY[ARCFACE_MODEL_ID],
            preferred_provider="auto",
        )


class FaceEngine:
    """End-to-end face detection, Umeyama alignment, cascade verification, FIQA, pose & liveness."""

    def __init__(
        self,
        models_dir: str,
        known_faces_dir: str,
        unknown_faces_dir: str,
        db_path: str,
        similarity_threshold: Optional[float] = None,
        ambiguity_margin: float = 0.07,
        det_score_threshold: float = 0.45,
        max_dynamic_per_person: int = 6,
        unknown_save_cooldown_sec: float = 5.0,
        max_unknown_files: int = 200,
        reembed_interval_frames: int = 4,
        face_model: str = "arcface_w600k_r50",
        secondary_face_model: Optional[str] = None,
        det_model: str = "det_10g.onnx",
        execution_provider: str = "auto",
        enable_fiqa: bool = True,
        enable_headpose: bool = True,
        enable_liveness: bool = False,
        liveness_threshold: float = 0.50,
        live_flip_tta: bool = False,
        track_pool_size: int = 8,
    ) -> None:
        self.models_dir = models_dir
        self.known_faces_dir = known_faces_dir
        self.unknown_faces_dir = unknown_faces_dir
        self.db_path = db_path
        self.requested_face_model = str(face_model or "arcface_w600k_r50")
        self.requested_secondary_model = secondary_face_model
        self.requested_det_model = str(det_model or "det_10g.onnx")
        self.execution_provider = str(execution_provider or "auto")
        self.enable_fiqa = bool(enable_fiqa)
        self.enable_headpose = bool(enable_headpose)
        self.enable_liveness = bool(enable_liveness)
        self.liveness_threshold = float(liveness_threshold)
        self.live_flip_tta = bool(live_flip_tta)
        self.track_pool_size = max(1, int(track_pool_size))

        self.primary_spec: FaceModelSpec = resolve_face_model_spec(
            "lvface_b" if self.requested_face_model == "auto" else self.requested_face_model
        )
        self.secondary_spec: Optional[FaceModelSpec] = None
        self.model_id: str = self.primary_spec.model_id
        self.similarity_threshold = (
            float(similarity_threshold)
            if similarity_threshold is not None
            else self.primary_spec.default_threshold
        )
        self._explicit_threshold = similarity_threshold is not None
        self.high_conf_threshold = self.primary_spec.high_conf_threshold
        self.ambiguity_margin = float(ambiguity_margin)
        self.det_score_threshold = float(det_score_threshold)
        self.max_dynamic_per_person = int(max_dynamic_per_person)
        self.unknown_save_cooldown_sec = float(unknown_save_cooldown_sec)
        self.max_unknown_files = int(max_unknown_files)
        self.reembed_interval_frames = max(1, int(reembed_interval_frames))

        self.detector: Optional[SCRFDDetector] = None
        self.embedder: Optional[ONNXFaceEmbedder] = None
        self.secondary_embedder: Optional[ONNXFaceEmbedder] = None
        self.fiqa: Optional[EDifFIQAQuality] = None
        self.headpose: Optional[HeadPoseEstimator] = None
        self.liveness: Optional[MiniFASNetLiveness] = None
        self.backend_name: str = "uninitialized"
        self.cache_db: Optional[FaceEmbeddingCacheDB] = None

        self.person_templates: Dict[str, List[np.ndarray]] = {}
        self.person_qualities: Dict[str, List[float]] = {}
        self.person_centroids: Dict[str, np.ndarray] = {}
        self.person_subcenters: Dict[str, List[np.ndarray]] = {}
        self.dynamic_templates: Dict[str, List[Tuple[np.ndarray, float]]] = {}
        self.secondary_templates: Dict[str, List[np.ndarray]] = {}

        self._lock = threading.RLock()
        self._tracks: List[_FaceTrack] = []
        self._next_track_id = 1
        self._unknown_entries: List[_UnknownEntry] = []
        self._unknown_cluster_last_save: Dict[int, float] = {}
        self._session_unknown_centroids: List[Tuple[int, np.ndarray]] = []
        self._next_unknown_cluster_id = 1

    def _resolve_installed_primary(self, face_dir: str) -> Tuple[FaceModelSpec, str]:
        req = self.requested_face_model.lower()
        candidates = (
            ["lvface_b", "glintr100", "adaface_ir_101", "arcface_w600k_r50"]
            if req == "auto"
            else [resolve_face_model_spec(req).model_id, "arcface_w600k_r50"]
        )
        for cid in dict.fromkeys(candidates):
            spec = FACE_MODEL_REGISTRY[cid]
            path = os.path.join(face_dir, spec.filename)
            if os.path.exists(path):
                return spec, path
        raise FileNotFoundError(
            f"No supported face recognition ONNX models found in {face_dir}. "
            "Run vision_microservice/setup_assets.py first."
        )

    def _resolve_installed_secondary(
        self, face_dir: str, primary_id: str
    ) -> Tuple[Optional[FaceModelSpec], Optional[str]]:
        req = str(self.requested_secondary_model or "").strip().lower()
        if not req or req == "none":
            return None, None
        candidates = (
            ["adaface_ir_101", "glintr100", "arcface_w600k_r50"]
            if req == "auto"
            else [resolve_face_model_spec(req).model_id]
        )
        for cid in candidates:
            if cid == primary_id:
                continue
            spec = FACE_MODEL_REGISTRY[cid]
            path = os.path.join(face_dir, spec.filename)
            if os.path.exists(path):
                return spec, path
        return None, None

    def _load_aux_models(self, face_dir: str) -> None:
        self.fiqa = None
        self.headpose = None
        self.liveness = None
        if self.enable_fiqa:
            p = os.path.join(face_dir, "ediffiqa_t.onnx")
            if os.path.exists(p):
                self.fiqa = EDifFIQAQuality(p)
        if self.enable_headpose:
            p = os.path.join(face_dir, "headpose_mobilenetv3_small.onnx")
            if os.path.exists(p):
                self.headpose = HeadPoseEstimator(p)
        if self.enable_liveness:
            v2 = os.path.join(face_dir, "minifasnet_v2.onnx")
            v1 = os.path.join(face_dir, "minifasnet_v1se.onnx")
            if os.path.exists(v2) or os.path.exists(v1):
                self.liveness = MiniFASNetLiveness(v2_path=v2, v1se_path=v1)

    def load(self) -> None:
        face_dir = os.path.join(self.models_dir, "face")
        det_candidates = [self.requested_det_model, "det_10g.onnx", "det_34g.onnx"]
        det_path = next(
            (os.path.join(face_dir, f) for f in dict.fromkeys(det_candidates) if os.path.exists(os.path.join(face_dir, f))),
            "",
        )
        if not det_path:
            raise FileNotFoundError(
                f"SCRFD face detector ONNX missing in {face_dir}. "
                "Run vision_microservice/setup_assets.py first."
            )

        with self._lock:
            spec, rec_path = self._resolve_installed_primary(face_dir)
            sec_spec, sec_path = self._resolve_installed_secondary(face_dir, spec.model_id)

            self.primary_spec = spec
            self.secondary_spec = sec_spec
            self.model_id = spec.model_id
            if not self._explicit_threshold:
                self.similarity_threshold = spec.default_threshold
            self.high_conf_threshold = spec.high_conf_threshold
            self.ambiguity_margin = spec.ambiguity_margin

            self.detector = SCRFDDetector(det_path, preferred_provider=self.execution_provider)
            self.embedder = ONNXFaceEmbedder(
                rec_path, spec, preferred_provider=self.execution_provider
            )
            self.secondary_embedder = (
                ONNXFaceEmbedder(sec_path, sec_spec, preferred_provider=self.execution_provider)
                if (sec_spec and sec_path)
                else None
            )
            self._load_aux_models(face_dir)

            det_label = "SCRFD-34GF" if "34g" in os.path.basename(det_path).lower() else "SCRFD-10GF"
            prov = "OpenVINO" if "OpenVINO" in self.embedder.active_provider else "ONNX CPU"
            sec_suffix = f" + {sec_spec.model_id}" if sec_spec else ""
            self.backend_name = f"{det_label} + {spec.display_name}{sec_suffix} ({prov})"

            if self.cache_db is not None:
                self.cache_db.close()
            self.cache_db = FaceEmbeddingCacheDB(self.db_path)
            self.load_known_faces()
            self._reload_and_index_unknowns()

    def close(self) -> None:
        with self._lock:
            if self.cache_db is not None:
                self.cache_db.close()
                self.cache_db = None

    def update_config(
        self,
        similarity_threshold: Optional[float] = None,
        legacy_tolerance: Optional[float] = None,
        enable_liveness: Optional[bool] = None,
        liveness_threshold: Optional[float] = None,
        live_flip_tta: Optional[bool] = None,
    ) -> None:
        with self._lock:
            if similarity_threshold is not None:
                self.similarity_threshold = float(np.clip(similarity_threshold, 0.25, 0.70))
                self._explicit_threshold = True
            elif legacy_tolerance is not None:
                tol = float(np.clip(legacy_tolerance, 0.40, 0.75))
                mapped = 0.50 - ((tol - 0.40) / 0.35) * 0.20
                self.similarity_threshold = float(np.clip(mapped, 0.28, 0.55))
                self._explicit_threshold = True
            if liveness_threshold is not None:
                self.liveness_threshold = float(np.clip(liveness_threshold, 0.20, 0.90))
            if live_flip_tta is not None:
                self.live_flip_tta = bool(live_flip_tta)
            if enable_liveness is not None:
                self.enable_liveness = bool(enable_liveness)
                if self.enable_liveness and self.liveness is None:
                    self._load_aux_models(os.path.join(self.models_dir, "face"))

    def reset_tracking(self) -> None:
        with self._lock:
            self._tracks.clear()
            self._next_track_id = 1
            self._session_unknown_centroids.clear()
            self._next_unknown_cluster_id = 1

    def _score_fiqa_or_heuristic(
        self,
        aligned_bgr_112: np.ndarray,
        lap_sharpness: float,
    ) -> float:
        if self.fiqa is not None:
            try:
                return self.fiqa.score_aligned(aligned_bgr_112)
            except Exception:
                pass
        return float(np.clip(lap_sharpness / 140.0, 0.0, 1.0))

    def _estimate_pose(
        self, bgr_frame: np.ndarray, box: Tuple[int, int, int, int]
    ) -> Tuple[Optional[float], Optional[float], Optional[float], str]:
        if self.headpose is None:
            return None, None, None, "frontal"
        try:
            angles = self.headpose.estimate(bgr_frame, box)
            if angles is None:
                return None, None, None, "frontal"
            pitch, yaw, roll = angles
            return pitch, yaw, roll, classify_pose_bucket(yaw, pitch)
        except Exception:
            return None, None, None, "frontal"

    def _detect_primary_face(
        self, bgr: np.ndarray, min_score: float = 0.40, pad_score: float = 0.25
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], int]:
        assert self.detector is not None
        dets, kpss = self.detector.detect(bgr, score_threshold=min_score, target_width=640)
        pad = 0
        src_img = bgr
        if len(dets) == 0:
            pad = 120
            src_img = cv2.copyMakeBorder(
                bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(128, 128, 128)
            )
            dets, kpss = self.detector.detect(src_img, score_threshold=pad_score, target_width=640)
        if len(dets) == 0:
            return src_img, None, None, pad
        areas = np.maximum(1.0, (dets[:, 2] - dets[:, 0]) * (dets[:, 3] - dets[:, 1]))
        best_idx = int(np.argmax(areas * dets[:, 4]))
        return src_img, dets[best_idx], kpss[best_idx], pad

    def _encode_enrollment_pair(
        self, img_path: str
    ) -> Tuple[Optional[np.ndarray], float, Optional[np.ndarray]]:
        """Encode primary (+ optional secondary) embedding and quality for one image."""
        if self.detector is None or self.embedder is None:
            return None, 0.0, None
        bgr = _load_image_exif_bgr(img_path, max_dim=1280)
        src_img, det, kps, pad = self._detect_primary_face(bgr)
        if det is None or kps is None:
            return None, 0.0, None
        mat = estimate_arcface_affine(kps)
        if mat is None:
            return None, 0.0, None
        aligned = warp_aligned_face(src_img, mat, 112)
        h, w = bgr.shape[:2]
        box = (
            max(0, min(w, int(round(det[0])) - pad)),
            max(0, min(h, int(round(det[1])) - pad)),
            max(0, min(w, int(round(det[2])) - pad)),
            max(0, min(h, int(round(det[3])) - pad)),
        )
        kps_orig = kps.copy()
        kps_orig[:, 0] -= pad
        kps_orig[:, 1] -= pad
        _, _, sharp = assess_face_quality(bgr, box, kps_orig, min_size=32, min_sharpness=20.0)
        quality = self._score_fiqa_or_heuristic(aligned, sharp)
        emb = self.embedder.embed_aligned(aligned, flip_tta=True)
        sec_emb = (
            self.secondary_embedder.embed_aligned(aligned, flip_tta=True)
            if self.secondary_embedder is not None
            else None
        )
        return emb, quality, sec_emb

    def _encode_enrollment_image(self, img_path: str) -> Optional[np.ndarray]:
        emb, _, _ = self._encode_enrollment_pair(img_path)
        return emb

    def _load_single_known_file(
        self, filepath: str, person_name: str, valid_paths: set[str]
    ) -> bool:
        abs_path = os.path.abspath(filepath)
        valid_paths.add(abs_path)
        sha = _file_sha256(abs_path)
        cached = (
            self.cache_db.get_embedding_with_quality(abs_path, person_name, sha, self.model_id)
            if self.cache_db
            else None
        )
        sec_cached = None
        if self.secondary_embedder is not None and self.secondary_spec and self.cache_db:
            sec_cached = self.cache_db.get_embedding(
                abs_path, person_name, sha, self.secondary_spec.model_id
            )

        need_primary = cached is None
        need_sec = self.secondary_embedder is not None and sec_cached is None
        if need_primary or need_sec:
            emb_new, qual_new, sec_new = self._encode_enrollment_pair(abs_path)
            if emb_new is None:
                return False
            if need_primary:
                cached = (emb_new, qual_new)
                if self.cache_db:
                    self.cache_db.put_embedding(
                        abs_path, person_name, sha, self.model_id, emb_new, quality=qual_new
                    )
            if need_sec and sec_new is not None and self.secondary_spec:
                sec_cached = sec_new
                if self.cache_db:
                    self.cache_db.put_embedding(
                        abs_path,
                        person_name,
                        sha,
                        self.secondary_spec.model_id,
                        sec_new,
                        quality=cached[1],
                    )

        assert cached is not None
        self.person_templates.setdefault(person_name, []).append(cached[0])
        self.person_qualities.setdefault(person_name, []).append(cached[1])
        if sec_cached is not None:
            self.secondary_templates.setdefault(person_name, []).append(sec_cached)
        return True

    def load_known_faces(self) -> Tuple[int, int]:
        """Load enrolled faces from known_faces/ using composite SQLite cache."""
        with self._lock:
            self.person_templates.clear()
            self.person_qualities.clear()
            self.person_centroids.clear()
            self.person_subcenters.clear()
            self.dynamic_templates.clear()
            self.secondary_templates.clear()
            os.makedirs(self.known_faces_dir, exist_ok=True)

            valid_paths: set[str] = set()
            for entry in sorted(os.listdir(self.known_faces_dir)):
                entry_path = os.path.join(self.known_faces_dir, entry)
                if os.path.isdir(entry_path):
                    loaded = 0
                    for fname in sorted(os.listdir(entry_path)):
                        if fname.lower().endswith(_VALID_EXTS):
                            if self._load_single_known_file(
                                os.path.join(entry_path, fname), entry, valid_paths
                            ):
                                loaded += 1
                            else:
                                print(f"  -> Warning: No usable face found in {entry}/{fname}")
                    if loaded > 0:
                        suffix = "s" if loaded > 1 else ""
                        print(f"  -> Learned face: {entry} ({loaded} reference image{suffix})")
                elif entry.lower().endswith(_VALID_EXTS):
                    name = os.path.splitext(entry)[0]
                    if self._load_single_known_file(entry_path, name, valid_paths):
                        print(f"  -> Learned face: {name} (1 reference image)")
                    else:
                        print(f"  -> Warning: No usable face found in {entry}")

            if self.cache_db:
                self.cache_db.prune_missing(valid_paths, self.model_id)
                if self.secondary_spec:
                    self.cache_db.prune_missing(valid_paths, self.secondary_spec.model_id)

            for person_name, embs in self.person_templates.items():
                quals = self.person_qualities.get(person_name, [0.5] * len(embs))
                cent = _dedup_weighted_centroid(embs, quals)
                if cent is not None:
                    self.person_centroids[person_name] = cent
                self.person_subcenters[person_name] = _build_diverse_subset(embs, quals, max_k=4)

            self.reset_tracking()
            total_embs = sum(len(v) for v in self.person_templates.values())
            people_word = "person" if len(self.person_templates) == 1 else "people"
            print(
                f"[Dhatri Vision] Loaded {total_embs} templates ({self.model_id}) for "
                f"{len(self.person_templates)} known {people_word}."
            )
            return len(self.person_templates), total_embs

    def _reload_and_index_unknowns(self) -> None:
        """Load cached unknown embeddings and index any orphaned image files."""
        if self.cache_db is None or self.embedder is None or self.detector is None:
            return
        max_cap = max(50, self.max_unknown_files)
        entries = self.cache_db.load_unknown_entries(self.model_id, max_items=max_cap)
        indexed = {os.path.abspath(e.filepath) for e in entries}

        if os.path.isdir(self.unknown_faces_dir):
            files = sorted(
                (
                    os.path.join(self.unknown_faces_dir, f)
                    for f in os.listdir(self.unknown_faces_dir)
                    if f.lower().endswith(_VALID_EXTS)
                ),
                key=lambda p: os.path.getmtime(p),
                reverse=True,
            )[:max_cap]
            for fpath in files:
                abs_p = os.path.abspath(fpath)
                if abs_p in indexed:
                    continue
                try:
                    bgr = _load_image_exif_bgr(abs_p, max_dim=640)
                    info = self.inspect_bgr_for_enrollment(bgr, compute_embedding=True)
                    if info.embedding is not None:
                        self.cache_db.put_unknown_embedding(
                            abs_p, self.model_id, info.embedding, sharpness=info.sharpness
                        )
                        entries.append(
                            _UnknownEntry(
                                filepath=abs_p,
                                embedding=info.embedding,
                                sharpness=info.sharpness,
                                created_at=os.path.getmtime(abs_p),
                            )
                        )
                        indexed.add(abs_p)
                except Exception:
                    continue

        self._unknown_entries = entries[:max_cap]

    @property
    def _saved_unknown_embs(self) -> List[np.ndarray]:
        return [e.embedding for e in self._unknown_entries]

    @_saved_unknown_embs.setter
    def _saved_unknown_embs(self, values: List[np.ndarray]) -> None:
        self._unknown_entries = [
            _UnknownEntry(filepath="", embedding=v, sharpness=0.0, created_at=time.time())
            for v in values
        ]

    def _ensure_person_dir(self, person_name: str) -> str:
        os.makedirs(self.known_faces_dir, exist_ok=True)
        person_dir = os.path.join(self.known_faces_dir, person_name)
        os.makedirs(person_dir, exist_ok=True)
        for ext in _VALID_EXTS:
            legacy_file = os.path.join(self.known_faces_dir, f"{person_name}{ext}")
            if os.path.isfile(legacy_file):
                dest = os.path.join(person_dir, os.path.basename(legacy_file))
                if not os.path.exists(dest):
                    shutil.move(legacy_file, dest)
        return person_dir

    @staticmethod
    def _crop_enrollment_face(
        bgr_frame: np.ndarray, box: Tuple[int, int, int, int], min_dim: int = 240
    ) -> np.ndarray:
        """Crop a generous portrait region around *box* so context & resolution stay high."""
        h, w = bgr_frame.shape[:2]
        x1, y1, x2, y2 = box
        fw, fh = max(1, x2 - x1), max(1, y2 - y1)
        pad_x = int(max(fw * 1.0, (min_dim - fw) * 0.5))
        pad_y = int(max(fh * 1.0, (min_dim - fh) * 0.5))
        return bgr_frame[
            max(0, y1 - pad_y) : min(h, y2 + pad_y),
            max(0, x1 - pad_x) : min(w, x2 + pad_x),
        ]

    def inspect_bgr_for_enrollment(
        self, bgr_frame: np.ndarray, compute_embedding: bool = False
    ) -> FaceInspectionResult:
        """Detect best face in a BGR frame and evaluate sharpness, FIQA, and 3D pose."""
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
            box = (
                max(0, min(w, int(round(det[0])) - pad)),
                max(0, min(h, int(round(det[1])) - pad)),
                max(0, min(w, int(round(det[2])) - pad)),
                max(0, min(h, int(round(det[3])) - pad)),
            )
            kps_orig = kps_src.copy()
            kps_orig[:, 0] -= pad
            kps_orig[:, 1] -= pad

            acceptable, high_quality, sharpness = assess_face_quality(
                bgr_frame, box, kps_orig, min_size=40, min_sharpness=40.0
            )
            pitch, yaw, roll, pose_bucket = self._estimate_pose(bgr_frame, box)
            fiqa_score = float(np.clip(sharpness / 140.0, 0.0, 1.0))
            emb: Optional[np.ndarray] = None
            mat = estimate_arcface_affine(kps_src)
            if mat is not None and (compute_embedding or self.fiqa is not None):
                aligned = warp_aligned_face(src_img, mat, 112)
                fiqa_score = self._score_fiqa_or_heuristic(aligned, sharpness)
                if compute_embedding and self.embedder is not None:
                    emb = self.embedder.embed_aligned(aligned, flip_tta=True)

        count = int(len(dets))
        prefix = f"{count} faces — using main face" if count > 1 else "Face locked"
        pose_txt = f", pose={pose_bucket}" if yaw is not None else ""
        if high_quality:
            status = f"Ready ({prefix}, sharp={sharpness:.0f}, q={fiqa_score:.2f}{pose_txt})"
        elif acceptable:
            status = f"Usable ({prefix}, sharp={sharpness:.0f}{pose_txt}) — steady for best shot"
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
            fiqa_score=fiqa_score,
            pose_yaw=yaw,
            pose_pitch=pitch,
            pose_roll=roll,
            pose_bucket=pose_bucket,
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

        verify_emb, verify_q, verify_sec = self._encode_enrollment_pair(out_path)
        if verify_emb is None:
            _safe_write_jpg(out_path, bgr_frame)
            verify_emb, verify_q, verify_sec = self._encode_enrollment_pair(out_path)
            if verify_emb is None:
                os.remove(out_path)
                raise ValueError("Could not align face landmarks after cropping.")

        if self.cache_db is not None:
            sha = _file_sha256(out_path)
            self.cache_db.put_embedding(
                os.path.abspath(out_path), clean_name, sha, self.model_id, verify_emb, quality=verify_q
            )
            if verify_sec is not None and self.secondary_spec is not None:
                self.cache_db.put_embedding(
                    os.path.abspath(out_path),
                    clean_name,
                    sha,
                    self.secondary_spec.model_id,
                    verify_sec,
                    quality=verify_q,
                )
        self.load_known_faces()
        return out_path, info

    def enroll_image_file(
        self, person_name: str, image_path: str
    ) -> Tuple[str, FaceInspectionResult]:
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
                    sha = _file_sha256(dest_path)
                    self.cache_db.put_embedding(
                        os.path.abspath(dest_path),
                        clean_name,
                        sha,
                        self.model_id,
                        info.embedding,
                        quality=info.fiqa_score,
                    )
                if _is_within_dir(src, self.unknown_faces_dir):
                    os.remove(src)
                    removed_unknown.append(src)
                promoted.append(dest_path)
            except Exception as exc:
                failures.append((src, str(exc)))

        if removed_unknown and self.cache_db is not None:
            self.cache_db.delete_unknown_embeddings(removed_unknown)
            self._reload_and_index_unknowns()
        if promoted:
            self.load_known_faces()
        return promoted, failures

    def promote_unknown_cluster(
        self, person_name: str, cluster_paths: Sequence[str], max_pick: int = 5
    ) -> Tuple[List[str], List[Tuple[str, str]]]:
        """Promote the top *max_pick* most diverse sharpest captures from a visitor cluster."""
        scored: List[Tuple[str, np.ndarray, float]] = []
        entry_map = {os.path.abspath(e.filepath): e for e in self._unknown_entries}
        for path in cluster_paths:
            entry = entry_map.get(os.path.abspath(path))
            if entry is not None:
                scored.append((path, entry.embedding, entry.sharpness))
        if len(scored) > max_pick:
            chosen_vecs = _build_diverse_subset(
                [s[1] for s in scored],
                [min(1.0, s[2] / 140.0) for s in scored],
                max_k=max_pick,
            )
            picked: List[str] = []
            for vec in chosen_vecs:
                best = max(scored, key=lambda s: float(np.dot(vec, s[1])))
                if best[0] not in picked:
                    picked.append(best[0])
            targets = picked
        else:
            targets = list(cluster_paths)
        return self.promote_unknown_files(person_name, targets)

    def delete_unknown_files(self, filepaths: Sequence[str]) -> int:
        deleted_paths: List[str] = []
        with self._lock:
            for path in filepaths:
                if _is_within_dir(path, self.unknown_faces_dir) and os.path.isfile(path):
                    os.remove(path)
                    deleted_paths.append(path)
            if deleted_paths and self.cache_db is not None:
                self.cache_db.delete_unknown_embeddings(deleted_paths)
                self._reload_and_index_unknowns()
        return len(deleted_paths)

    def list_enrolled_people(self) -> List[Dict[str, Any]]:
        """List every enrolled person, reference photos, and weak-profile hint."""
        os.makedirs(self.known_faces_dir, exist_ok=True)
        people_files: Dict[str, List[str]] = {}
        for entry in sorted(os.listdir(self.known_faces_dir)):
            entry_path = os.path.join(self.known_faces_dir, entry)
            if os.path.isdir(entry_path):
                imgs = [
                    os.path.join(entry_path, f)
                    for f in sorted(os.listdir(entry_path))
                    if f.lower().endswith(_VALID_EXTS)
                ]
                if imgs:
                    people_files.setdefault(entry, []).extend(imgs)
            elif entry.lower().endswith(_VALID_EXTS):
                people_files.setdefault(os.path.splitext(entry)[0], []).append(entry_path)

        out: List[Dict[str, Any]] = []
        for name, files in sorted(people_files.items(), key=lambda kv: kv[0].lower()):
            dims: List[int] = []
            for fp in files[:10]:
                try:
                    with Image.open(fp) as im:
                        dims.append(min(im.size))
                except Exception:
                    continue
            avg_px = int(round(float(np.mean(dims)))) if dims else 0
            out.append(
                {
                    "name": name,
                    "count": len(files),
                    "templates": len(self.person_templates.get(name, [])),
                    "files": files,
                    "avg_face_px": avg_px,
                    "weak_profile": bool(avg_px > 0 and avg_px < 120),
                }
            )
        return out

    def list_unknown_captures(self, limit: int = 60) -> List[str]:
        if not os.path.isdir(self.unknown_faces_dir):
            return []
        files = [
            os.path.join(self.unknown_faces_dir, f)
            for f in os.listdir(self.unknown_faces_dir)
            if f.lower().endswith(_VALID_EXTS)
        ]
        files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return files[: max(1, int(limit))]

    def list_unknown_clusters(self, sim_threshold: float = 0.52) -> List[Dict[str, Any]]:
        """Group unknown_faces/ captures into visitor clusters sorted by recency & sharpness."""
        with self._lock:
            valid = [
                (e.filepath, e.embedding, e.sharpness)
                for e in self._unknown_entries
                if e.filepath and os.path.isfile(e.filepath)
            ]
        groups = _cluster_embeddings(valid, sim_threshold=sim_threshold)
        out: List[Dict[str, Any]] = []
        for idx, grp in enumerate(groups, start=1):
            grp_sorted = sorted(grp, key=lambda x: x[2], reverse=True)
            out.append(
                {
                    "cluster_id": idx,
                    "count": len(grp_sorted),
                    "representative": grp_sorted[0][0],
                    "best_sharpness": round(grp_sorted[0][2], 1),
                    "files": [x[0] for x in grp_sorted],
                }
            )
        return out

    def delete_enrolled_photo(self, person_name: str, filepath: str) -> Tuple[int, int]:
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
        clean_name = sanitize_person_name(person_name)
        with self._lock:
            person_dir = os.path.join(self.known_faces_dir, clean_name)
            if _is_within_dir(person_dir, self.known_faces_dir) and os.path.isdir(person_dir):
                shutil.rmtree(person_dir)
            for ext in _VALID_EXTS:
                single_file = os.path.join(self.known_faces_dir, f"{clean_name}{ext}")
                if _is_within_dir(single_file, self.known_faces_dir) and os.path.isfile(single_file):
                    os.remove(single_file)
            return self.load_known_faces()

    def _score_person(self, embedding: np.ndarray, name: str) -> float:
        static_list = self.person_templates[name]
        dyn_list = [e for e, _ in self.dynamic_templates.get(name, [])]
        all_refs = static_list + dyn_list
        max_tpl = max(float(np.dot(embedding, ref)) for ref in all_refs)
        centroid = self.person_centroids.get(name)
        cent_sim = float(np.dot(embedding, centroid)) if centroid is not None else max_tpl
        subcenters = self.person_subcenters.get(name)
        sub_sim = (
            max(float(np.dot(embedding, sc)) for sc in subcenters)
            if subcenters
            else max_tpl
        )
        return max(cent_sim, 0.55 * max_tpl + 0.25 * sub_sim + 0.20 * cent_sim)

    def _match_embedding_detailed(
        self, embedding: np.ndarray
    ) -> Tuple[str, float, int, bool, float]:
        """Return (name, best_score, confidence, is_ambiguous, margin_over_second)."""
        if not self.person_templates:
            return "Unknown", 0.0, 0, False, 0.0

        person_scores = sorted(
            ((name, self._score_person(embedding, name)) for name in self.person_templates),
            key=lambda item: item[1],
            reverse=True,
        )
        best_name, best_score = person_scores[0]
        conf = similarity_to_confidence(
            best_score, self.similarity_threshold, self.high_conf_threshold
        )
        margin = best_score - person_scores[1][1] if len(person_scores) >= 2 else best_score

        if best_score < self.similarity_threshold:
            return "Unknown", best_score, conf, False, margin
        if len(person_scores) >= 2 and margin < self.ambiguity_margin:
            return "Unknown", best_score, conf, True, margin
        return best_name, best_score, conf, False, margin

    def match_embedding(self, embedding: np.ndarray) -> Tuple[str, float, int]:
        name, score, conf, _, _ = self._match_embedding_detailed(embedding)
        return name, score, conf

    def _verify_with_secondary(
        self,
        aligned_bgr_112: np.ndarray,
        primary_name: str,
        primary_score: float,
        primary_margin: float,
        is_ambiguous: bool,
    ) -> Tuple[str, float, int, bool]:
        """Cascade secondary diverse backbone on borderline or ambiguous tracks."""
        if (
            self.secondary_embedder is None
            or self.secondary_spec is None
            or not self.secondary_templates
        ):
            return primary_name, primary_score, similarity_to_confidence(
                primary_score, self.similarity_threshold, self.high_conf_threshold
            ), is_ambiguous

        thr = self.similarity_threshold
        borderline = (thr - 0.08) <= primary_score <= (thr + 0.14)
        needs_check = borderline or is_ambiguous or primary_margin < (self.ambiguity_margin + 0.06)
        if not needs_check:
            return primary_name, primary_score, similarity_to_confidence(
                primary_score, thr, self.high_conf_threshold
            ), is_ambiguous

        sec_emb = self.secondary_embedder.embed_aligned(aligned_bgr_112, flip_tta=False)
        sec_thr = self.secondary_spec.default_threshold
        sec_scores = sorted(
            (
                (name, max(float(np.dot(sec_emb, r)) for r in refs))
                for name, refs in self.secondary_templates.items()
            ),
            key=lambda kv: kv[1],
            reverse=True,
        )
        if not sec_scores:
            return primary_name, primary_score, similarity_to_confidence(
                primary_score, thr, self.high_conf_threshold
            ), is_ambiguous

        sec_best_name, sec_best_score = sec_scores[0]
        sec_margin = sec_best_score - sec_scores[1][1] if len(sec_scores) >= 2 else sec_best_score
        # Require agreement when borderline; accept fused decision if margins strongly agree
        pri_norm = (primary_score - thr) / 0.15
        sec_norm = (sec_best_score - sec_thr) / 0.15
        if primary_name == sec_best_name and primary_name != "Unknown":
            fused_sim = max(primary_score, thr + 0.15 * (0.55 * pri_norm + 0.45 * sec_norm))
            return primary_name, fused_sim, similarity_to_confidence(
                fused_sim, thr, self.high_conf_threshold
            ), False
        if primary_name == "Unknown" and sec_best_score >= sec_thr + 0.08 and sec_margin >= 0.08:
            # Secondary confidently resolves a borderline primary miss (e.g. blur/dark)
            if primary_score >= thr - 0.08:
                fused_sim = thr + 0.02
                return sec_best_name, fused_sim, similarity_to_confidence(
                    fused_sim, thr, self.high_conf_threshold
                ), False
        if primary_name != "Unknown" and sec_best_score < sec_thr - 0.05:
            return "Unknown", primary_score, similarity_to_confidence(
                primary_score, thr, self.high_conf_threshold
            ), True
        return primary_name, primary_score, similarity_to_confidence(
            primary_score, thr, self.high_conf_threshold
        ), is_ambiguous

    def _maybe_cache_dynamic(
        self,
        raw_name: str,
        embedding: np.ndarray,
        raw_score: float,
        raw_margin: float,
        quality: float,
        high_quality: bool,
    ) -> None:
        """Cache diverse, high-quality raw-matched frames (never smoothed labels)."""
        if not high_quality or raw_name == "Unknown":
            return
        strict_learn_thresh = max(0.60, self.similarity_threshold + 0.20)
        if raw_score < strict_learn_thresh or raw_margin < max(0.12, self.ambiguity_margin * 1.5):
            return
        existing_static = self.person_templates.get(raw_name, [])
        dyn = self.dynamic_templates.setdefault(raw_name, [])
        all_existing = existing_static + [e for e, _ in dyn]
        if all_existing:
            if max(float(np.dot(embedding, ref)) for ref in all_existing) >= 0.92:
                return
        dyn.append((embedding, quality))
        if len(dyn) > self.max_dynamic_per_person:
            # Evict most redundant / lowest-quality dynamic template instead of FIFO
            worst_idx = 0
            worst_value = 1e9
            for idx, (cand_vec, cand_q) in enumerate(dyn):
                others = existing_static + [e for j, (e, _) in enumerate(dyn) if j != idx]
                redundancy = max(float(np.dot(cand_vec, o)) for o in others) if others else 0.0
                value = (1.0 - redundancy) + 0.25 * cand_q
                if value < worst_value:
                    worst_value = value
                    worst_idx = idx
            dyn.pop(worst_idx)

    def _assign_session_unknown_cluster(self, embedding: np.ndarray) -> int:
        best_cid = -1
        best_sim = 0.52
        for idx, (cid, cent) in enumerate(self._session_unknown_centroids):
            sim = float(np.dot(embedding, cent))
            if sim >= best_sim:
                best_sim = sim
                best_cid = idx
        if best_cid >= 0:
            cid, cent = self._session_unknown_centroids[best_cid]
            self._session_unknown_centroids[best_cid] = (cid, _normalize_vec(0.8 * cent + 0.2 * embedding))
            return cid
        cid = self._next_unknown_cluster_id
        self._next_unknown_cluster_id += 1
        self._session_unknown_centroids.append((cid, embedding))
        if len(self._session_unknown_centroids) > 32:
            self._session_unknown_centroids.pop(0)
        return cid

    def _maybe_save_unknown(
        self,
        raw_frame: np.ndarray,
        box: Tuple[int, int, int, int],
        det_score: float,
        embedding: np.ndarray,
        acceptable_quality: bool,
        sharpness: float,
        track: _FaceTrack,
    ) -> None:
        if not acceptable_quality or det_score < 0.55:
            return
        now = time.time()
        if (now - track.last_unknown_save_ts) < self.unknown_save_cooldown_sec:
            return

        # Check existing unknown gallery for duplicate; replace if dramatically sharper
        best_idx = -1
        best_sim = 0.62
        for idx, entry in enumerate(self._unknown_entries):
            sim = float(np.dot(embedding, entry.embedding))
            if sim >= best_sim:
                best_sim = sim
                best_idx = idx

        h, w = raw_frame.shape[:2]
        x1, y1, x2, y2 = box
        fw, fh = max(1, x2 - x1), max(1, y2 - y1)
        pad_x = int(max(0.65 * fw, (224 - fw) * 0.5))
        pad_y = int(max(0.65 * fh, (224 - fh) * 0.5))
        crop = raw_frame[
            max(0, y1 - pad_y) : min(h, y2 + pad_y),
            max(0, x1 - pad_x) : min(w, x2 + pad_x),
        ]
        if crop.size == 0:
            return

        if best_idx >= 0:
            existing = self._unknown_entries[best_idx]
            if (
                existing.filepath
                and os.path.isfile(existing.filepath)
                and sharpness > existing.sharpness * 1.25 + 10.0
            ):
                _safe_write_jpg(existing.filepath, crop, quality=95)
                existing.embedding = embedding
                existing.sharpness = sharpness
                if self.cache_db is not None:
                    self.cache_db.put_unknown_embedding(
                        existing.filepath, self.model_id, embedding, sharpness=sharpness
                    )
                track.last_unknown_save_ts = now
            return

        if self.max_unknown_files <= 0:
            return
        os.makedirs(self.unknown_faces_dir, exist_ok=True)
        existing_files = [
            f for f in os.listdir(self.unknown_faces_dir) if f.lower().endswith(_VALID_EXTS)
        ]
        if len(existing_files) >= self.max_unknown_files:
            return

        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out_path = os.path.join(self.unknown_faces_dir, f"unknown_{ts_str}.jpg")
        _safe_write_jpg(out_path, crop, quality=95)
        if self.cache_db is not None:
            self.cache_db.put_unknown_embedding(
                out_path, self.model_id, embedding, sharpness=sharpness
            )
        self._unknown_entries.append(
            _UnknownEntry(
                filepath=os.path.abspath(out_path),
                embedding=embedding,
                sharpness=sharpness,
                created_at=now,
            )
        )
        track.last_unknown_save_ts = now
        cap = max(50, self.max_unknown_files)
        if len(self._unknown_entries) > cap:
            self._unknown_entries.pop(0)

    def _person_box_has_face(
        self, pbox: Tuple[int, int, int, int], dets: np.ndarray
    ) -> bool:
        px1, py1, px2, py2 = pbox
        for d in dets:
            fcx = 0.5 * (d[0] + d[2])
            fcy = 0.5 * (d[1] + d[3])
            if px1 <= fcx <= px2 and py1 <= fcy <= py2:
                return True
        return False

    def detect_faces_with_roi(
        self,
        inference_bgr: np.ndarray,
        person_boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
        existing_dets: Optional[np.ndarray] = None,
        existing_kpss: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run SCRFD full-frame once (if not passed), plus ROI search on uncovered person boxes."""
        assert self.detector is not None
        if existing_dets is not None and existing_kpss is not None:
            dets, kpss = existing_dets, existing_kpss
        else:
            dets, kpss = self.detector.detect(
                inference_bgr, score_threshold=self.det_score_threshold, target_width=640
            )
        if not person_boxes:
            return dets, kpss

        h, w = inference_bgr.shape[:2]
        uncovered = [
            pb
            for pb in sorted(
                person_boxes,
                key=lambda b: max(0, b[2] - b[0]) * max(0, b[3] - b[1]),
                reverse=True,
            )
            if (len(dets) == 0 or not self._person_box_has_face(pb, dets))
        ][:3]
        if not uncovered:
            return dets, kpss

        all_dets = [dets] if len(dets) > 0 else []
        all_kpss = [kpss] if len(kpss) > 0 else []
        for px1, py1, px2, py2 in uncovered:
            pw, ph = px2 - px1, py2 - py1
            if pw < 70 or ph < 70:
                continue
            rx1 = max(0, int(px1 - 0.08 * pw))
            ry1 = max(0, int(py1 - 0.08 * ph))
            rx2 = min(w, int(px2 + 0.08 * pw))
            ry2 = min(h, int(py1 + 0.65 * ph))
            if (rx2 - rx1) < 48 or (ry2 - ry1) < 48:
                continue
            roi = inference_bgr[ry1:ry2, rx1:rx2]
            r_dets, r_kpss = self.detector.detect(
                roi, score_threshold=max(0.35, self.det_score_threshold - 0.05), target_width=480
            )
            if len(r_dets) == 0:
                continue
            r_dets, r_kpss = r_dets.copy(), r_kpss.copy()
            r_dets[:, [0, 2]] += rx1
            r_dets[:, [1, 3]] += ry1
            r_kpss[:, :, 0] += rx1
            r_kpss[:, :, 1] += ry1
            all_dets.append(r_dets)
            all_kpss.append(r_kpss)

        if not all_dets:
            return np.zeros((0, 5), dtype=np.float32), np.zeros((0, 5, 2), dtype=np.float32)
        merged_d = np.vstack(all_dets)
        merged_k = np.vstack(all_kpss)
        if len(all_dets) > 1:
            return self.detector._nms_merge(
                merged_d[:, 4], merged_d[:, :4], merged_k, max(0.35, self.det_score_threshold - 0.05)
            )
        return merged_d, merged_k

    def detect_full_frame(self, inference_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Run full-frame SCRFD once so main_vision_service can overlap with YOLO cleanly."""
        with self._lock:
            if self.detector is None or inference_bgr is None:
                return np.zeros((0, 5), dtype=np.float32), np.zeros((0, 5, 2), dtype=np.float32)
            return self.detector.detect(
                inference_bgr, score_threshold=self.det_score_threshold, target_width=640
            )

    def _pool_track_embedding(
        self, track: _FaceTrack, emb: np.ndarray, quality: float
    ) -> np.ndarray:
        """Quality-weighted L2-normalized embedding pool with ID-switch guard."""
        if track.pooled_history:
            prev_mean = _normalize_vec(np.mean([e for e, _ in track.pooled_history], axis=0))
            if float(np.dot(emb, prev_mean)) < 0.25:
                track.pooled_history.clear()
                track.recent_votes.clear()
        track.pooled_history.append((emb, max(0.15, float(quality))))
        if len(track.pooled_history) > self.track_pool_size:
            track.pooled_history.pop(0)
        stacked = np.stack([e for e, _ in track.pooled_history], axis=0)
        weights = np.asarray([q for _, q in track.pooled_history], dtype=np.float32)
        return _normalize_vec(np.sum(stacked * weights[:, None], axis=0))

    def _match_track(
        self, box: Tuple[int, int, int, int], matched_ids: set[int]
    ) -> Tuple[Optional[_FaceTrack], float]:
        best_track: Optional[_FaceTrack] = None
        best_iou = 0.0
        for trk in self._tracks:
            if trk.track_id in matched_ids:
                continue
            iou_val = _iou(trk.box, box)
            if iou_val >= 0.45 and iou_val > best_iou:
                best_iou = iou_val
                best_track = trk
        return best_track, best_iou

    def process_frame(
        self,
        inference_bgr: np.ndarray,
        raw_bgr: Optional[np.ndarray] = None,
        person_boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
        precomputed_dets: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> List[FaceRecognitionResult]:
        """Detect on enhanced frame, recognize/quality/liveness on raw frame with track pooling."""
        with self._lock:
            return self._process_frame_locked(
                inference_bgr, raw_bgr, person_boxes, precomputed_dets
            )

    def _smooth_votes(
        self, track: _FaceTrack, raw_name: str, raw_sim: float, raw_conf: int
    ) -> Tuple[str, float, int]:
        track.recent_votes.append((raw_name, raw_sim))
        if len(track.recent_votes) > 3:
            track.recent_votes.pop(0)
        if raw_name != "Unknown" or len(track.recent_votes) < 2:
            return raw_name, raw_sim, raw_conf
        known_votes = [v for v in track.recent_votes if v[0] != "Unknown"]
        if len(known_votes) < 2:
            return raw_name, raw_sim, raw_conf
        counts: Dict[str, int] = {}
        for v_name, _ in known_votes:
            counts[v_name] = counts.get(v_name, 0) + 1
        top_name = max(counts, key=lambda k: counts[k])
        if counts[top_name] >= 2:
            mean_sim = float(np.mean([s for n, s in known_votes if n == top_name]))
            return top_name, mean_sim, similarity_to_confidence(
                mean_sim, self.similarity_threshold, self.high_conf_threshold
            )
        return raw_name, raw_sim, raw_conf

    def _process_single_face(
        self,
        raw_src: np.ndarray,
        det: np.ndarray,
        kps: np.ndarray,
        matched_ids: set[int],
    ) -> Optional[FaceRecognitionResult]:
        assert self.embedder is not None
        h, w = raw_src.shape[:2]
        x1 = max(0, int(round(det[0])))
        y1 = max(0, int(round(det[1])))
        x2 = min(w, int(round(det[2])))
        y2 = min(h, int(round(det[3])))
        det_score = float(det[4])
        if (x2 - x1) < 24 or (y2 - y1) < 24:
            return None

        box = (x1, y1, x2, y2)
        acceptable_q, high_q, sharpness = assess_face_quality(raw_src, box, kps)
        best_track, best_iou = self._match_track(box, matched_ids)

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
            matched_ids.add(best_track.track_id)
            return FaceRecognitionResult(
                box=box,
                det_score=det_score,
                name=best_track.name,
                similarity=best_track.similarity,
                confidence=best_track.confidence,
                is_known=best_track.is_known,
                is_good_quality=acceptable_q,
                track_id=best_track.track_id,
                quality_score=best_track.quality_score,
                pose_yaw=best_track.pose_yaw,
                pose_pitch=best_track.pose_pitch,
                pose_bucket=best_track.pose_bucket,
                is_live=best_track.is_live,
                liveness_score=best_track.liveness_score,
                is_ambiguous=best_track.is_ambiguous,
                model_id=self.model_id,
            )

        mat = estimate_arcface_affine(kps)
        if mat is None:
            return None
        # Always crop alignment from RAW (un-CLAHE) frame to match enrollment domain
        aligned = warp_aligned_face(raw_src, mat, 112)
        quality_score = self._score_fiqa_or_heuristic(aligned, sharpness)
        embedding = self.embedder.embed_aligned(aligned, flip_tta=self.live_flip_tta)

        if best_track is None:
            best_track = _FaceTrack(track_id=self._next_track_id, box=box)
            self._next_track_id += 1
            self._tracks.append(best_track)
        matched_ids.add(best_track.track_id)
        best_track.box = box
        best_track.frames_since_embed = 0
        best_track.misses = 0
        best_track.quality_score = quality_score

        # Passive anti-spoofing (evaluated on new tracks or every refresh cycle)
        if self.enable_liveness and self.liveness is not None and self.liveness.available:
            is_live, live_score = self.liveness.predict(
                raw_src, box, threshold=self.liveness_threshold
            )
            best_track.is_live = is_live
            best_track.liveness_score = live_score
        else:
            best_track.is_live = True
            best_track.liveness_score = 1.0

        pitch, yaw, _, pose_bucket = self._estimate_pose(raw_src, box)
        best_track.pose_pitch = pitch
        best_track.pose_yaw = yaw
        best_track.pose_bucket = pose_bucket

        # Single-frame raw match for safe dynamic caching; pooled match for stable identity
        raw_name, raw_sim, _, raw_ambig, raw_margin = self._match_embedding_detailed(embedding)

        # Selective Flip-TTA on borderline scores when global live_flip_tta is off
        if not self.live_flip_tta and (self.similarity_threshold - 0.08) <= raw_sim <= (
            self.similarity_threshold + 0.12
        ):
            embedding = self.embedder.embed_aligned(aligned, flip_tta=True)
            raw_name, raw_sim, _, raw_ambig, raw_margin = self._match_embedding_detailed(embedding)

        pooled = self._pool_track_embedding(best_track, embedding, quality_score)
        best_track.embedding = pooled
        p_name, p_sim, p_conf, p_ambig, p_margin = self._match_embedding_detailed(pooled)

        # Cascaded secondary model confirmation when ambiguous or borderline
        v_name, v_sim, v_conf, v_ambig = self._verify_with_secondary(
            aligned, p_name, p_sim, p_margin, p_ambig
        )

        final_name, final_sim, final_conf = self._smooth_votes(best_track, v_name, v_sim, v_conf)
        best_track.name = final_name
        best_track.similarity = final_sim
        best_track.confidence = final_conf
        best_track.is_known = final_name != "Unknown"
        best_track.is_ambiguous = v_ambig

        if best_track.is_live:
            if raw_name != "Unknown" and not raw_ambig:
                self._maybe_cache_dynamic(
                    raw_name, embedding, raw_sim, raw_margin, quality_score, high_q
                )
            elif not best_track.is_known:
                best_track.unknown_cluster_id = self._assign_session_unknown_cluster(pooled)
                self._maybe_save_unknown(
                    raw_src, box, det_score, embedding, acceptable_q, sharpness, best_track
                )
        else:
            best_track.unknown_cluster_id = None

        return FaceRecognitionResult(
            box=box,
            det_score=det_score,
            name=final_name,
            similarity=final_sim,
            confidence=final_conf,
            is_known=best_track.is_known,
            is_good_quality=acceptable_q,
            track_id=best_track.track_id,
            quality_score=quality_score,
            pose_yaw=yaw,
            pose_pitch=pitch,
            pose_bucket=pose_bucket,
            is_live=best_track.is_live,
            liveness_score=best_track.liveness_score,
            is_ambiguous=v_ambig,
            unknown_cluster_id=best_track.unknown_cluster_id if not best_track.is_known else None,
            model_id=self.model_id,
        )

    def _process_frame_locked(
        self,
        inference_bgr: np.ndarray,
        raw_bgr: Optional[np.ndarray] = None,
        person_boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
        precomputed_dets: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> List[FaceRecognitionResult]:
        if self.detector is None or self.embedder is None or inference_bgr is None:
            return []

        raw_src = raw_bgr if raw_bgr is not None else inference_bgr
        ex_dets, ex_kpss = precomputed_dets if precomputed_dets is not None else (None, None)
        dets, kpss = self.detect_faces_with_roi(
            inference_bgr,
            person_boxes=person_boxes,
            existing_dets=ex_dets,
            existing_kpss=ex_kpss,
        )
        if len(dets) == 0:
            self._age_unmatched_tracks(set())
            return []

        results: List[FaceRecognitionResult] = []
        matched_ids: set[int] = set()
        for det, kps in zip(dets, kpss):
            item = self._process_single_face(raw_src, det, kps, matched_ids)
            if item is not None:
                results.append(item)

        self._age_unmatched_tracks(matched_ids)
        return results

    def _age_unmatched_tracks(self, matched_ids: set[int]) -> None:
        surviving = []
        for trk in self._tracks:
            if trk.track_id not in matched_ids:
                trk.misses += 1
            if trk.misses <= 2:
                surviving.append(trk)
        self._tracks = surviving
