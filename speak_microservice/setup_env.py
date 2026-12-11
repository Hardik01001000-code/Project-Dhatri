"""Download and safely extract OpenVoice V2 checkpoints."""

from __future__ import annotations

import os
import shutil
import urllib.request
import zipfile

CHECKPOINTS_URL = "https://huggingface.co/cqchangm/openvoice2/resolve/main/checkpoints_v2_0417.zip"


def _safe_extract_zip(zip_ref: zipfile.ZipFile, dest_dir: str) -> None:
    dest_real = os.path.realpath(dest_dir)
    for member in zip_ref.infolist():
        target = os.path.realpath(os.path.join(dest_dir, member.filename))
        if not (target == dest_real or target.startswith(dest_real + os.sep)):
            raise RuntimeError(f"Unsafe zip member path detected: {member.filename}")
    zip_ref.extractall(dest_dir)


def download_openvoice_v2_checkpoints() -> None:
    """Download OpenVoice V2 checkpoints ZIP with streaming I/O and safe extraction."""
    base_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."
    zip_path = os.path.join(base_dir, "checkpoints_v2_0417.zip")

    print(f"Downloading OpenVoice V2 checkpoints from {CHECKPOINTS_URL}...")
    req = urllib.request.Request(CHECKPOINTS_URL, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=60) as response, open(zip_path, "wb") as out_file:
            shutil.copyfileobj(response, out_file, length=1024 * 1024)

        print("Download complete. Extracting...")
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            _safe_extract_zip(zip_ref, base_dir)
        print(f"Extracted to {base_dir}")
    finally:
        if os.path.exists(zip_path):
            os.remove(zip_path)


if __name__ == "__main__":
    download_openvoice_v2_checkpoints()
