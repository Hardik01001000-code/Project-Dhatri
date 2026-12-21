"""Pluggable face recognition, FIQA, head-pose, and anti-spoofing ONNX backends."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class FaceModelSpec:
    """Verified specification for a local face recognition ONNX model."""

    model_id: str
    display_name: str
    filename: str
    url: str
    sha256: str
    swap_rb: bool
    input_mean: float
    input_std: float
    default_threshold: float
    high_conf_threshold: float
    ambiguity_margin: float
    license_note: str


FACE_MODEL_REGISTRY: Dict[str, FaceModelSpec] = {
    "arcface_w600k_r50": FaceModelSpec(
        model_id="arcface_w600k_r50",
        display_name="ArcFace-R50 (WebFace600K)",
        filename="w600k_r50.onnx",
        url="https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
        sha256="80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f",
        swap_rb=True,
        input_mean=127.5,
        input_std=127.5,
        default_threshold=0.40,
        high_conf_threshold=0.78,
        ambiguity_margin=0.07,
        license_note="Non-commercial research (InsightFace buffalo_l)",
    ),
    "glintr100": FaceModelSpec(
        model_id="glintr100",
        display_name="ArcFace-R100 (Glint360K / antelopev2)",
        filename="glintr100.onnx",
        url="https://huggingface.co/rupeshs/antelopev2/resolve/main/glintr100.onnx",
        sha256="4ab1d6435d639628a6f3e5008dd4f929edf4c4124b1a7169e1048f9fef534cdf",
        swap_rb=True,
        input_mean=127.5,
        input_std=127.5,
        default_threshold=0.42,
        high_conf_threshold=0.80,
        ambiguity_margin=0.07,
        license_note="Non-commercial research (InsightFace antelopev2)",
    ),
    "lvface_s": FaceModelSpec(
        model_id="lvface_s",
        display_name="LVFace-S ViT (Glint360K)",
        filename="LVFace-S_Glint360K.onnx",
        url=(
            "https://huggingface.co/bytedance-research/LVFace/resolve/main/"
            "LVFace-S_Glint360K/LVFace-S_Glint360K.onnx"
        ),
        sha256="cd09f27c82ce0a3633fb8b1966d779a7171b23aa4f14ca0de6edf9677573d119",
        swap_rb=True,
        input_mean=127.5,
        input_std=127.5,
        default_threshold=0.32,
        high_conf_threshold=0.68,
        ambiguity_margin=0.07,
        license_note="MIT (ByteDance LVFace)",
    ),
    "lvface_b": FaceModelSpec(
        model_id="lvface_b",
        display_name="LVFace-B ViT (Glint360K)",
        filename="LVFace-B_Glint360K.onnx",
        url=(
            "https://huggingface.co/bytedance-research/LVFace/resolve/main/"
            "LVFace-B_Glint360K/LVFace-B_Glint360K.onnx"
        ),
        sha256="9d834ed8e927fd35b9123b2bf97c40aad05785b1f9ecfb1c4c1f6242d38d1382",
        swap_rb=True,
        input_mean=127.5,
        input_std=127.5,
        default_threshold=0.32,
        high_conf_threshold=0.68,
        ambiguity_margin=0.07,
        license_note="MIT (ByteDance LVFace)",
    ),
    "adaface_ir_101": FaceModelSpec(
        model_id="adaface_ir_101",
        display_name="AdaFace-IR101 (WebFace12M)",
        filename="adaface_ir_101.onnx",
        url="https://huggingface.co/yakhyo/uniface-weights/resolve/main/adaface_ir_101.onnx",
        sha256="f2eb07d03de0af560a82e1214df799fec5e09375d43521e2868f9dc387e5a43e",
        swap_rb=False,  # AdaFace expects BGR input space
        input_mean=127.5,
        input_std=127.5,
        default_threshold=0.38,
        high_conf_threshold=0.75,
        ambiguity_margin=0.07,
        license_note="Non-commercial research (AdaFace WebFace12M)",
    ),
}

AUXILIARY_FACE_MODELS: Dict[str, Tuple[str, str, str]] = {
    "scrfd_34g": (
        "det_34g.onnx",
        "https://huggingface.co/immich-app/scrfd_34g_gnkps/resolve/main/detection/model.onnx",
        "aa19f0e7f4d120d4cf990086639ab74a0136adceaebd232e0dc4745e0cfd4257",
    ),
    "ediffiqa_t": (
        "ediffiqa_t.onnx",
        "https://huggingface.co/yakhyo/uniface-weights/resolve/main/ediffiqa_t.onnx",
        "7a83be63e6583ec5800fa0762e219b65b4b9f1721c4d210bfe2f16c0478832bb",
    ),
    "headpose_mobilenetv3_small": (
        "headpose_mobilenetv3_small.onnx",
        "https://huggingface.co/yakhyo/uniface-weights/resolve/main/headpose_mobilenetv3_small.onnx",
        "e8ae4d932b3d13221638fc72e171603e020c6da28b770753f76146867f40e190",
    ),
    "minifasnet_v2": (
        "minifasnet_v2.onnx",
        "https://huggingface.co/yakhyo/uniface-weights/resolve/main/minifasnet_v2.onnx",
        "b32929adc2d9c34b9486f8c4c7bc97c1b69bc0ea9befefc380e4faae4e463907",
    ),
    "minifasnet_v1se": (
        "minifasnet_v1se.onnx",
        "https://huggingface.co/yakhyo/uniface-weights/resolve/main/minifasnet_v1se.onnx",
        "ebab7f90c7833fbccd46d3a555410e78d969db5438e169b6524be444862b3676",
    ),
    "2d_106": (
        "2d_106.onnx",
        "https://huggingface.co/yakhyo/uniface-weights/resolve/main/2d_106.onnx",
        "f001b856447c413801ef5c42091ed0cd516fcd21f2d6b79635b1e733a7109dbf",
    ),
}


def recommended_cpu_threads() -> int:
    """Pick balanced ORT intra-op threads (empirically optimal on hybrid 8C/12T CPUs)."""
    cpus = os.cpu_count() or 4
    if cpus >= 10:
        return 6
    if cpus >= 6:
        return 4
    return max(1, cpus // 2)


def make_onnx_session_options(ort_mod: Any, intra_threads: Optional[int] = None) -> Any:
    """Build ONNXRuntime SessionOptions leaving headroom for Listen, Speak, and Brain."""
    opts = ort_mod.SessionOptions()
    opts.intra_op_num_threads = (
        max(1, int(intra_threads)) if intra_threads is not None else recommended_cpu_threads()
    )
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort_mod.GraphOptimizationLevel.ORT_ENABLE_ALL
    return opts


def create_onnx_session(
    model_path: str,
    preferred_provider: str = "auto",
    intra_threads: Optional[int] = None,
) -> Tuple[Any, str]:
    """Create an ONNXRuntime InferenceSession with clean provider fallback."""
    import onnxruntime as ort

    ort.set_default_logger_severity(3)
    available = set(ort.get_available_providers())
    pref = str(preferred_provider or "auto").lower()

    providers: List[Any] = []
    if pref in ("auto", "openvino") and "OpenVINOExecutionProvider" in available:
        providers.append(("OpenVINOExecutionProvider", {"device_type": "CPU"}))
    elif pref == "openvino_gpu" and "OpenVINOExecutionProvider" in available:
        providers.append(("OpenVINOExecutionProvider", {"device_type": "GPU"}))
    if pref in ("auto", "cuda") and "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    if pref in ("directml", "dml") and "DmlExecutionProvider" in available:
        providers.append("DmlExecutionProvider")
    providers.append("CPUExecutionProvider")

    opts = make_onnx_session_options(ort, intra_threads=intra_threads)
    try:
        sess = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
    except Exception:
        sess = ort.InferenceSession(
            model_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
    active = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
    return sess, active


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _rotation_matrix_to_euler_deg(rot: np.ndarray) -> Tuple[float, float, float]:
    """Convert 3x3 ZYX rotation matrix into (pitch, yaw, roll) in degrees."""
    r = np.asarray(rot, dtype=np.float64)
    sy = float(np.sqrt(r[0, 0] ** 2 + r[1, 0] ** 2))
    if sy < 1e-6:
        pitch = float(np.arctan2(-r[1, 2], r[1, 1]))
        yaw = float(np.arctan2(-r[2, 0], sy))
        roll = 0.0
    else:
        pitch = float(np.arctan2(r[2, 1], r[2, 2]))
        yaw = float(np.arctan2(-r[2, 0], sy))
        roll = float(np.arctan2(r[1, 0], r[0, 0]))
    return (
        float(np.degrees(pitch)),
        float(np.degrees(yaw)),
        float(np.degrees(roll)),
    )


def _safe_crop_scaled(image: np.ndarray, box: Sequence[int], scale: float) -> Optional[np.ndarray]:
    src_h, src_w = image.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    bw = x2 - x1
    bh = y2 - y1
    if bw <= 0 or bh <= 0:
        return None
    eff_scale = min((src_h - 1) / bh, (src_w - 1) / bw, float(scale))
    new_w = bw * eff_scale
    new_h = bh * eff_scale
    cx = x1 + bw * 0.5
    cy = y1 + bh * 0.5
    cx1 = max(0, int(cx - new_w * 0.5))
    cy1 = max(0, int(cy - new_h * 0.5))
    cx2 = min(src_w - 1, int(cx + new_w * 0.5))
    cy2 = min(src_h - 1, int(cy + new_h * 0.5))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    return image[cy1 : cy2 + 1, cx1 : cx2 + 1]


def _make_blob(aligned_bgr_112: np.ndarray, spec: FaceModelSpec) -> np.ndarray:
    if aligned_bgr_112.shape[0] != 112 or aligned_bgr_112.shape[1] != 112:
        aligned_bgr_112 = cv2.resize(aligned_bgr_112, (112, 112), interpolation=cv2.INTER_AREA)
    return cv2.dnn.blobFromImage(
        aligned_bgr_112,
        1.0 / spec.input_std,
        (112, 112),
        (spec.input_mean, spec.input_mean, spec.input_mean),
        swapRB=spec.swap_rb,
    )


class ONNXFaceEmbedder:
    """Unified 112x112 512-d face embedder supporting ArcFace, LVFace, and AdaFace."""

    def __init__(
        self,
        model_path: str,
        spec: FaceModelSpec,
        preferred_provider: str = "auto",
        intra_threads: Optional[int] = None,
    ) -> None:
        self.model_path = model_path
        self.spec = spec
        self.session, self.active_provider = create_onnx_session(
            model_path,
            preferred_provider=preferred_provider,
            intra_threads=intra_threads,
        )
        self.input_name = self.session.get_inputs()[0].name

    def embed_with_norm(
        self, aligned_bgr_112: np.ndarray, flip_tta: bool = False
    ) -> Tuple[np.ndarray, float]:
        """Return (L2-normalized 512-d embedding, raw feature L2 norm)."""
        blob = _make_blob(aligned_bgr_112, self.spec)
        raw = self.session.run(None, {self.input_name: blob})[0][0].astype(np.float32)
        feat_norm = float(np.linalg.norm(raw))
        emb = raw / feat_norm if feat_norm > 0.0 else raw

        if flip_tta:
            flipped = cv2.flip(aligned_bgr_112, 1)
            blob_f = _make_blob(flipped, self.spec)
            raw_f = self.session.run(None, {self.input_name: blob_f})[0][0].astype(np.float32)
            norm_f = float(np.linalg.norm(raw_f))
            emb_f = raw_f / norm_f if norm_f > 0.0 else raw_f
            combined = 0.5 * emb + 0.5 * emb_f
            c_norm = float(np.linalg.norm(combined))
            emb = combined / c_norm if c_norm > 0.0 else combined
            feat_norm = 0.5 * (feat_norm + norm_f)

        return emb, feat_norm

    def embed_aligned(self, aligned_bgr_112: np.ndarray, flip_tta: bool = False) -> np.ndarray:
        emb, _ = self.embed_with_norm(aligned_bgr_112, flip_tta=flip_tta)
        return emb


class EDifFIQAQuality:
    """eDifFIQA ONNX face image quality estimator operating on 112x112 aligned crops."""

    def __init__(self, model_path: str, intra_threads: int = 2) -> None:
        self.session, self.active_provider = create_onnx_session(
            model_path, preferred_provider="cpu", intra_threads=intra_threads
        )
        in_cfg = self.session.get_inputs()[0]
        self.input_name = in_cfg.name
        shape = in_cfg.shape
        self.input_size = (
            int(shape[3]) if isinstance(shape[3], int) else 112,
            int(shape[2]) if isinstance(shape[2], int) else 112,
        )
        self.output_name = self.session.get_outputs()[0].name

    def score_aligned(self, aligned_bgr_112: np.ndarray) -> float:
        blob = cv2.dnn.blobFromImage(
            aligned_bgr_112,
            1.0 / 127.5,
            self.input_size,
            (127.5, 127.5, 127.5),
            swapRB=True,
        )
        out = self.session.run([self.output_name], {self.input_name: blob})[0]
        return float(np.clip(float(np.squeeze(out)), 0.0, 1.0))


class HeadPoseEstimator:
    """MobileNetV3 direct 3D rotation-matrix head pose estimator (pitch/yaw/roll deg)."""

    _MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    _STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, model_path: str, intra_threads: int = 2) -> None:
        self.session, self.active_provider = create_onnx_session(
            model_path, preferred_provider="cpu", intra_threads=intra_threads
        )
        in_cfg = self.session.get_inputs()[0]
        self.input_name = in_cfg.name
        shape = in_cfg.shape
        self.input_size = (
            int(shape[3]) if isinstance(shape[3], int) else 224,
            int(shape[2]) if isinstance(shape[2], int) else 224,
        )
        self.output_name = self.session.get_outputs()[0].name

    def estimate(self, bgr_frame: np.ndarray, box: Sequence[int]) -> Optional[Tuple[float, float, float]]:
        """Return (pitch, yaw, roll) degrees from slightly padded face box crop."""
        crop = _safe_crop_scaled(bgr_frame, box, scale=1.35)
        if crop is None or crop.size == 0:
            return None
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, self.input_size, interpolation=cv2.INTER_LINEAR)
        arr = (resized.astype(np.float32) / 255.0 - self._MEAN) / self._STD
        blob = np.transpose(arr, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
        rot = self.session.run([self.output_name], {self.input_name: blob})[0][0]
        return _rotation_matrix_to_euler_deg(rot)


class MiniFASNetLiveness:
    """Dual-scale MiniFASNet (V2 @ 2.7x + V1SE @ 4.0x) passive anti-spoofing ensemble."""

    def __init__(
        self,
        v2_path: Optional[str] = None,
        v1se_path: Optional[str] = None,
        intra_threads: int = 2,
    ) -> None:
        self.models: List[Tuple[Any, str, str, Tuple[int, int], float]] = []
        for path, scale in ((v2_path, 2.7), (v1se_path, 4.0)):
            if path and os.path.exists(path):
                sess, _ = create_onnx_session(
                    path, preferred_provider="cpu", intra_threads=intra_threads
                )
                in_cfg = sess.get_inputs()[0]
                shape = in_cfg.shape
                size = (
                    int(shape[3]) if isinstance(shape[3], int) else 80,
                    int(shape[2]) if isinstance(shape[2], int) else 80,
                )
                self.models.append(
                    (sess, in_cfg.name, sess.get_outputs()[0].name, size, scale)
                )

    @property
    def available(self) -> bool:
        return bool(self.models)

    def predict(
        self, bgr_frame: np.ndarray, box: Sequence[int], threshold: float = 0.50
    ) -> Tuple[bool, float]:
        """Return (is_live, p_real) using raw 0..255 BGR crops (Silent-Face convention)."""
        if not self.models or bgr_frame is None or bgr_frame.size == 0:
            return True, 1.0
        probs_sum = np.zeros(3, dtype=np.float64)
        used = 0
        for sess, in_name, out_name, size, scale in self.models:
            crop = _safe_crop_scaled(bgr_frame, box, scale=scale)
            if crop is None or crop.size == 0:
                continue
            resized = cv2.resize(crop, size, interpolation=cv2.INTER_LINEAR)
            # MiniFASNet expects unnormalized 0..255 float32 BGR tensor in NCHW
            blob = np.transpose(resized.astype(np.float32), (2, 0, 1))[np.newaxis, ...]
            logits = sess.run([out_name], {in_name: blob})[0]
            probs = _softmax(logits)[0]
            if probs.shape[0] == 3:
                probs_sum += probs
                used += 1
        if used == 0:
            return True, 1.0
        avg = probs_sum / float(used)
        p_real = float(avg[1])
        return p_real > float(threshold), p_real


def classify_pose_bucket(yaw: float, pitch: float) -> str:
    """Bucket 3D head pose into enrollment/matching pose classes."""
    if yaw <= -18.0:
        return "right"
    if yaw >= 18.0:
        return "left"
    if pitch >= 16.0:
        return "up"
    if pitch <= -16.0:
        return "down"
    return "frontal"


def resolve_face_model_spec(model_id: Optional[str]) -> FaceModelSpec:
    """Resolve user config value to a known FaceModelSpec, falling back cleanly."""
    key = str(model_id or "arcface_w600k_r50").strip().lower()
    if key in FACE_MODEL_REGISTRY:
        return FACE_MODEL_REGISTRY[key]
    aliases = {
        "r50": "arcface_w600k_r50",
        "buffalo_l": "arcface_w600k_r50",
        "w600k_r50": "arcface_w600k_r50",
        "r100": "glintr100",
        "antelopev2": "glintr100",
        "lvface": "lvface_b",
        "adaface": "adaface_ir_101",
    }
    return FACE_MODEL_REGISTRY[aliases.get(key, "arcface_w600k_r50")]


def list_available_face_models(face_models_dir: str) -> List[Dict[str, Any]]:
    """Return metadata for registered face recognizers and whether downloaded locally."""
    out: List[Dict[str, Any]] = []
    for spec in FACE_MODEL_REGISTRY.values():
        path = os.path.join(face_models_dir, spec.filename)
        out.append(
            {
                "model_id": spec.model_id,
                "display_name": spec.display_name,
                "filename": spec.filename,
                "installed": os.path.exists(path),
                "default_threshold": spec.default_threshold,
                "license_note": spec.license_note,
            }
        )
    return out
