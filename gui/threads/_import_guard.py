"""Thread-safe heavy ML import coordinator for GUI background worker threads.

Serializes first-time Python imports across BrainThread, ListenThread, and
SpeakThread so concurrent CPython module loads cannot trigger:
- ``ImportError: cannot import name 'AutoTokenizer' from 'transformers'``
  (when ``ctranslate2`` inside ListenThread imports ``transformers`` while
  ``melo`` inside SpeakThread awaits ``transformers/__init__.py`` swapping
  ``sys.modules['transformers']`` to ``_LazyModule``), or
- ``numpy._typing`` partially-initialized circular import errors.
"""

from __future__ import annotations

import importlib
import os
import sys
import threading

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ML_IMPORT_LOCK = threading.RLock()
_CORE_PREIMPORTED = False


def ensure_transformers_ready() -> None:
    """Resolve live ``transformers`` ``_LazyModule`` and BERT auto classes."""
    with ML_IMPORT_LOCK:
        imported = importlib.import_module("transformers")
        tf_mod = sys.modules.get("transformers", imported)
        if not hasattr(tf_mod, "AutoTokenizer"):
            tf_mod = importlib.reload(tf_mod)
        getattr(tf_mod, "AutoTokenizer")
        getattr(tf_mod, "AutoModelForMaskedLM")


def preimport_base_ml() -> None:
    """Quickly pre-import shared lightweight array/hub modules if needed."""
    global _CORE_PREIMPORTED
    with ML_IMPORT_LOCK:
        if _CORE_PREIMPORTED:
            return
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        for mod_name in ("numpy", "scipy", "tokenizers", "huggingface_hub"):
            try:
                importlib.import_module(mod_name)
            except ImportError:
                pass
        _CORE_PREIMPORTED = True
