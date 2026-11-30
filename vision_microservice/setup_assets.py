"""Download and verify vision model assets for Project Dhatri."""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import urllib.request
import zipfile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
FACE_MODELS_DIR = os.path.join(MODELS_DIR, "face")

BUFFALO_L_URL = (
    "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
)
BUFFALO_L_SHA256 = (
    "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f"
)
REQUIRED_FACE_MODELS = ("det_10g.onnx", "w600k_r50.onnx")
YOLO_MODELS = (
    "yolo26s.pt",
    "yolo26m.pt",
    "yoloe-26s-seg.pt",
    "yoloe-26m-seg.pt",
)
EXTRA_TEXT_ASSETS = ("mobileclip2_b.ts",)


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_yolo_models() -> None:
    os.environ["YOLO_VERBOSE"] = "False"
    os.environ["YOLO_SYNC"] = "False"
    from ultralytics import YOLO, settings
    from ultralytics.utils.downloads import attempt_download_asset

    try:
        settings.update({"sync": False})
    except Exception:
        pass
    os.makedirs(MODELS_DIR, exist_ok=True)
    for model_name in YOLO_MODELS:
        target_path = os.path.join(MODELS_DIR, model_name)
        if os.path.exists(target_path):
            print(f"[Setup] {model_name} already exists at {target_path}")
            continue
        print(f"[Setup] Downloading {model_name}...")
        # Ultralytics downloads into CWD when passed a bare filename; normalize to MODELS_DIR.
        prev_cwd = os.getcwd()
        try:
            os.chdir(MODELS_DIR)
            YOLO(model_name)
        finally:
            os.chdir(prev_cwd)
        if not os.path.exists(target_path):
            raise FileNotFoundError(f"Expected {model_name} at {target_path}")
        print(f"[Setup] Ready: {target_path}")

    for asset_name in EXTRA_TEXT_ASSETS:
        target_path = os.path.join(MODELS_DIR, asset_name)
        if os.path.exists(target_path):
            print(f"[Setup] {asset_name} already exists at {target_path}")
            continue
        print(f"[Setup] Downloading {asset_name}...")
        resolved = attempt_download_asset(target_path)
        if os.path.abspath(resolved) != os.path.abspath(target_path) and os.path.exists(resolved):
            shutil.copy2(resolved, target_path)
        if not os.path.exists(target_path):
            raise FileNotFoundError(f"Expected {asset_name} at {target_path}")
        print(f"[Setup] Ready: {target_path}")


def download_face_models() -> None:
    os.makedirs(FACE_MODELS_DIR, exist_ok=True)
    if all(os.path.exists(os.path.join(FACE_MODELS_DIR, f)) for f in REQUIRED_FACE_MODELS):
        print(f"[Setup] InsightFace ONNX models already present in {FACE_MODELS_DIR}")
        return

    zip_path = os.path.join(FACE_MODELS_DIR, "buffalo_l.zip")
    print("[Setup] Downloading InsightFace buffalo_l (det_10g.onnx + w600k_r50.onnx)...")
    urllib.request.urlretrieve(BUFFALO_L_URL, zip_path)

    actual_hash = _sha256_file(zip_path)
    if actual_hash != BUFFALO_L_SHA256:
        os.remove(zip_path)
        raise RuntimeError(
            f"SHA-256 mismatch for buffalo_l.zip: expected {BUFFALO_L_SHA256}, got {actual_hash}"
        )

    with zipfile.ZipFile(zip_path, "r") as archive:
        for member in archive.namelist():
            basename = os.path.basename(member)
            if basename in REQUIRED_FACE_MODELS:
                dest = os.path.join(FACE_MODELS_DIR, basename)
                with archive.open(member) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                print(f"[Setup] Extracted {basename} -> {dest}")

    os.remove(zip_path)


def verify_assets() -> None:
    import onnxruntime as ort
    from ultralytics import YOLO

    project_root = os.path.dirname(BASE_DIR)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    from vision_microservice.object_engine import (
        DEFAULT_OPEN_VOCAB_CLASSES,
        is_yoloe_model,
        load_or_build_yoloe_text_pe,
    )

    for model_name in YOLO_MODELS:
        model_path = os.path.join(MODELS_DIR, model_name)
        model = YOLO(model_path)
        print(f"[Verify] YOLO OK: {model_name} ({len(model.names)} classes)")

    for asset_name in EXTRA_TEXT_ASSETS:
        asset_path = os.path.join(MODELS_DIR, asset_name)
        if not os.path.exists(asset_path):
            raise FileNotFoundError(f"Missing text encoder asset: {asset_path}")
        print(f"[Verify] Asset OK: {asset_name} ({os.path.getsize(asset_path) / (1024 * 1024):.1f} MB)")

    for model_name in YOLO_MODELS:
        if not is_yoloe_model(model_name):
            continue
        model_path = os.path.join(MODELS_DIR, model_name)
        pe = load_or_build_yoloe_text_pe(MODELS_DIR, model_path, DEFAULT_OPEN_VOCAB_CLASSES)
        print(f"[Verify] YOLOE PE cache OK: {model_name} shape={tuple(pe.shape)}")

    for onnx_name in REQUIRED_FACE_MODELS:
        onnx_path = os.path.join(FACE_MODELS_DIR, onnx_name)
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        ins = [(i.name, i.shape) for i in sess.get_inputs()]
        outs = [(o.name, o.shape) for o in sess.get_outputs()]
        print(f"[Verify] ONNX OK: {onnx_name} inputs={ins} outputs={len(outs)}")


def main() -> None:
    try:
        download_yolo_models()
        download_face_models()
        verify_assets()
        print("[Setup] All vision assets downloaded and verified.")
    except Exception as exc:
        print(f"[Setup] ERROR: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
