"""Pre-download Faster-Whisper multilingual models into listen_microservice/models/."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Sequence

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

DEFAULT_MODELS = ("small", "large-v3-turbo")


def download_whisper_models(
    models: Sequence[str] = DEFAULT_MODELS,
    models_dir: str | None = None,
) -> list[tuple[str, str]]:
    """Download each Faster-Whisper CTranslate2 snapshot into ``models_dir``."""
    # Ensure online download works even if caller inherited HF_HUB_OFFLINE=1
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"

    from faster_whisper.utils import download_model

    target_dir = models_dir or os.path.join(BASE_DIR, "models")
    os.makedirs(target_dir, exist_ok=True)
    cached: list[tuple[str, str]] = []
    for name in models:
        clean_name = name.strip()
        if not clean_name:
            continue
        print(f"[Dhatri Listen] Caching Faster-Whisper model '{clean_name}' -> {target_dir} ...")
        snapshot_path = download_model(clean_name, cache_dir=target_dir)
        print(f"[Dhatri Listen] Cached '{clean_name}' at: {snapshot_path}")
        cached.append((clean_name, snapshot_path))
    return cached


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download Faster-Whisper multilingual models for offline Dhatri listening."
    )
    parser.add_argument(
        "models",
        nargs="*",
        default=list(DEFAULT_MODELS),
        help="Model names to cache (default: small large-v3-turbo)",
    )
    args = parser.parse_args()
    download_whisper_models(args.models)


if __name__ == "__main__":
    main()
