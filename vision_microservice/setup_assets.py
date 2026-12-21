"""Download and verify vision model assets for Project Dhatri."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import urllib.request
import zipfile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
FACE_MODELS_DIR = os.path.join(MODELS_DIR, "face")

PROJECT_ROOT = os.path.dirname(BASE_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from vision_microservice.face_backends import (  # noqa: E402
    AUXILIARY_FACE_MODELS,
    FACE_MODEL_REGISTRY,
)

BUFFALO_L_URL = (
    "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
)
BUFFALO_L_SHA256 = (
    "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f"
)
REQUIRED_FACE_MODELS = ("det_10g.onnx", "w600k_r50.onnx")
DEFAULT_UPGRADE_FACE_MODELS = ("lvface_b", "adaface_ir_101")
DEFAULT_AUX_FACE_MODELS = (
    "scrfd_34g",
    "ediffiqa_t",
    "headpose_mobilenetv3_small",
    "minifasnet_v2",
    "minifasnet_v1se",
)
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


def _download_verified(url: str, dest_path: str, expected_sha256: str, label: str) -> None:
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    if os.path.exists(dest_path) and _sha256_file(dest_path) == expected_sha256:
        print(f"[Setup] {label} already verified at {dest_path}")
        return
    tmp_path = f"{dest_path}.part"
    print(f"[Setup] Downloading {label}...")
    req = urllib.request.Request(url, headers={"User-Agent": "ProjectDhatri/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_path, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    actual_hash = _sha256_file(tmp_path)
    if actual_hash != expected_sha256:
        os.remove(tmp_path)
        raise RuntimeError(
            f"SHA-256 mismatch for {label}: expected {expected_sha256}, got {actual_hash}"
        )
    os.replace(tmp_path, dest_path)
    mb = os.path.getsize(dest_path) / (1024 * 1024)
    print(f"[Setup] Ready: {dest_path} ({mb:.1f} MB)")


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


def download_face_models(
    upgrade_ids: tuple[str, ...] = DEFAULT_UPGRADE_FACE_MODELS,
    aux_ids: tuple[str, ...] = DEFAULT_AUX_FACE_MODELS,
    include_base_buffalo: bool = True,
) -> None:
    os.makedirs(FACE_MODELS_DIR, exist_ok=True)
    if include_base_buffalo and not all(
        os.path.exists(os.path.join(FACE_MODELS_DIR, f)) for f in REQUIRED_FACE_MODELS
    ):
        zip_path = os.path.join(FACE_MODELS_DIR, "buffalo_l.zip")
        _download_verified(BUFFALO_L_URL, zip_path, BUFFALO_L_SHA256, "buffalo_l.zip")
        with zipfile.ZipFile(zip_path, "r") as archive:
            for member in archive.namelist():
                basename = os.path.basename(member)
                if basename in REQUIRED_FACE_MODELS:
                    dest = os.path.join(FACE_MODELS_DIR, basename)
                    with archive.open(member) as src, open(dest, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    print(f"[Setup] Extracted {basename} -> {dest}")
        os.remove(zip_path)
    elif include_base_buffalo:
        print(f"[Setup] InsightFace baseline models already present in {FACE_MODELS_DIR}")

    for model_id in upgrade_ids:
        spec = FACE_MODEL_REGISTRY[model_id]
        dest = os.path.join(FACE_MODELS_DIR, spec.filename)
        _download_verified(spec.url, dest, spec.sha256, spec.display_name)

    for aux_id in aux_ids:
        fname, url, sha = AUXILIARY_FACE_MODELS[aux_id]
        dest = os.path.join(FACE_MODELS_DIR, fname)
        _download_verified(url, dest, sha, f"aux:{aux_id}")


def verify_assets(verify_yolo: bool = True) -> None:
    import onnxruntime as ort

    if verify_yolo:
        from ultralytics import YOLO
        from vision_microservice.object_engine import (
            DEFAULT_OPEN_VOCAB_CLASSES,
            is_yoloe_model,
            load_or_build_yoloe_text_pe,
        )

        for model_name in YOLO_MODELS:
            model_path = os.path.join(MODELS_DIR, model_name)
            if not os.path.exists(model_path):
                continue
            model = YOLO(model_path)
            print(f"[Verify] YOLO OK: {model_name} ({len(model.names)} classes)")

        for asset_name in EXTRA_TEXT_ASSETS:
            asset_path = os.path.join(MODELS_DIR, asset_name)
            if os.path.exists(asset_path):
                mb = os.path.getsize(asset_path) / (1024 * 1024)
                print(f"[Verify] Asset OK: {asset_name} ({mb:.1f} MB)")

        for model_name in YOLO_MODELS:
            if not is_yoloe_model(model_name):
                continue
            model_path = os.path.join(MODELS_DIR, model_name)
            if os.path.exists(model_path):
                pe = load_or_build_yoloe_text_pe(MODELS_DIR, model_path, DEFAULT_OPEN_VOCAB_CLASSES)
                print(f"[Verify] YOLOE PE cache OK: {model_name} shape={tuple(pe.shape)}")

    if os.path.isdir(FACE_MODELS_DIR):
        for fname in sorted(os.listdir(FACE_MODELS_DIR)):
            if not fname.endswith(".onnx"):
                continue
            onnx_path = os.path.join(FACE_MODELS_DIR, fname)
            sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            ins = [(i.name, i.shape) for i in sess.get_inputs()]
            outs = [(o.name, o.shape) for o in sess.get_outputs()]
            print(f"[Verify] ONNX OK: {fname} inputs={ins} outputs={len(outs)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download/verify Dhatri vision assets.")
    parser.add_argument("--face-only", action="store_true", help="Skip YOLO downloads.")
    parser.add_argument("--no-upgrade-face", action="store_true", help="Skip SOTA face packs.")
    parser.add_argument(
        "--with-glintr100", action="store_true", help="Also download antelopev2 glintr100.onnx."
    )
    parser.add_argument(
        "--with-lvface-s", action="store_true", help="Also download LVFace-S_Glint360K.onnx."
    )
    args = parser.parse_args()

    try:
        if not args.face_only:
            download_yolo_models()
        upgrades: list[str] = [] if args.no_upgrade_face else list(DEFAULT_UPGRADE_FACE_MODELS)
        if args.with_glintr100 and "glintr100" not in upgrades:
            upgrades.append("glintr100")
        if args.with_lvface_s and "lvface_s" not in upgrades:
            upgrades.append("lvface_s")
        aux = () if args.no_upgrade_face else DEFAULT_AUX_FACE_MODELS
        download_face_models(upgrade_ids=tuple(upgrades), aux_ids=aux)
        verify_assets(verify_yolo=not args.face_only)
        print("[Setup] All requested vision assets downloaded and verified.")
    except Exception as exc:
        print(f"[Setup] ERROR: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
