"""Persona compatibility shim preserving GUI HUD & Settings references."""

from __future__ import annotations

import json
import os
from typing import Any

_BRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
_PROFILE_PATH = os.path.join(_BRAIN_DIR, "profile.json")


def _load_json(path: str, default: Any = None) -> Any:
    if not os.path.exists(path):
        return {} if default is None else default
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (json.JSONDecodeError, OSError):
        return {} if default is None else default


def build_static_system_prompt() -> str:
    return ""


def build_system_prompt() -> str:
    return ""


def get_user_profile() -> dict[str, Any]:
    return {}


def get_learnings() -> list[str]:
    return []


def clear_learnings() -> int:
    return 0


def clear_profile() -> None:
    pass
