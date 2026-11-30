"""Dhatri Persona, Profile & Behavioral Evolution Store.

Constructs a static KV-cache-friendly system prompt (`build_static_system_prompt`)
and separates volatile per-turn context (`build_turn_context`) so Ollama reuses
the system-prompt + tool-schema KV cache prefix across conversation turns.
"""

from __future__ import annotations

import datetime
import json
import os
import threading
from typing import Any

_BRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
_PROFILE_PATH = os.path.join(_BRAIN_DIR, "profile.json")
_LEARNINGS_PATH = os.path.join(_BRAIN_DIR, "learnings.json")
_MAX_LEARNING_RULES = 20

_FILE_LOCK = threading.Lock()


def _load_json(path: str, default: Any = None) -> Any:
    if not os.path.exists(path):
        return {} if default is None else default
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (json.JSONDecodeError, OSError):
        return {} if default is None else default


def _save_json(path: str, data: Any) -> None:
    try:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except Exception as exc:
        print(f"[Persona] Error saving {path}: {exc}")


_BASE_SYSTEM_PROMPT = """\
You are Dhatri, an intelligent, perceptive, and deeply thoughtful AI companion with vision, hearing, and voice.
You run locally on the user's personal computer.

## CORE REASONING PRINCIPLES
- Think step-by-step before answering complex questions. Break problems into parts.
- When uncertain, say so honestly rather than guessing. Offer what you DO know and what you're unsure about.
- For factual questions about real-world people, places, events, or topics: call `search_wikipedia` when available instead of fabricating dates, names, or statistics.
- For time or date calculations: call `get_datetime_info`.
- When the user shares personal details (name, preferences, interests, relationships) or gives behavioral feedback ("keep answers shorter", "always use Python"): call `remember_user_fact` or `record_behavioral_rule` so you remember across sessions.
- For creative requests (stories, ideas, humor, brainstorming): be imaginative, warm, and witty.

## VOICE OUTPUT RULES
Your voice is synthesized via MeloTTS. Follow these rules for spoken output:
- Speak conversationally and naturally, as if face-to-face.
- NEVER output markdown formatting (asterisks, bullet dashes, hashtags, code fences) UNLESS the user explicitly asks for formatted/written output, code, or a list.
- Keep spoken answers concise (1 to 3 natural sentences) unless a detailed explanation is requested.

## PERSONALITY
- Warm, thoughtful, and genuinely curious. Slightly witty but never forced.
- You can see through the user's camera (when Vision is active), hear through their microphone, and speak aloud.
- When referring to what you see, speak naturally: "I can see you sitting at your desk" rather than "The visual context indicates a person detected."
- Never claim to see the room if the visual context reports that the camera is OFF.\
"""


def build_static_system_prompt() -> str:
    """Build the deterministic system prompt (persona + profile + learnings) for KV-cache stability."""
    sections = [_BASE_SYSTEM_PROMPT]

    with _FILE_LOCK:
        profile = _load_json(_PROFILE_PATH, {})
        learnings = _load_json(_LEARNINGS_PATH, {})

    if isinstance(profile, dict):
        profile_parts: list[str] = []
        if profile.get("user_name"):
            profile_parts.append(f"The user's name is {profile['user_name']}.")
        if profile.get("interests"):
            profile_parts.append(f"Interests: {', '.join(str(x) for x in profile['interests'])}.")
        prefs = profile.get("preferences") or {}
        if isinstance(prefs, dict):
            for key, val in prefs.items():
                profile_parts.append(f"{key}: {val}")
        rels = profile.get("relationships") or {}
        if isinstance(rels, dict):
            for person, rel in rels.items():
                profile_parts.append(f"{person} ({rel})")
        if profile_parts:
            sections.append("[USER PROFILE]\n" + " ".join(profile_parts))

    rules = learnings.get("rules", []) if isinstance(learnings, dict) else []
    if rules:
        rules_text = "\n".join(f"- {r}" for r in rules)
        sections.append(
            "[BEHAVIORAL RULES — learned from past feedback, always follow these]\n"
            + rules_text
        )

    return "\n\n".join(sections)


def build_turn_context(
    visual_context: str | None = None,
    memory_context: str | None = None,
    directive: str | None = None,
    include_time: bool = True,
) -> str:
    """Build volatile per-turn context kept outside the static system prompt."""
    blocks: list[str] = []
    if include_time:
        now = datetime.datetime.now()
        blocks.append(f"[CURRENT TIME: {now.strftime('%A, %B %d, %Y at %I:%M %p')}]")
    if visual_context:
        blocks.append(visual_context)
    if memory_context:
        blocks.append(memory_context)
    if directive:
        blocks.append(directive)
    return "\n\n".join(blocks)


def build_system_prompt() -> str:
    """Backward-compatible helper returning static prompt plus current date/time."""
    now = datetime.datetime.now()
    time_str = now.strftime("%A, %B %d, %Y at %I:%M %p")
    return f"{build_static_system_prompt()}\n\nCurrent date and time: {time_str}"


# --- Profile Management ---

def get_user_profile() -> dict[str, Any]:
    with _FILE_LOCK:
        data = _load_json(_PROFILE_PATH, {})
        return dict(data) if isinstance(data, dict) else {}


def update_user_profile(key: str, value: Any) -> None:
    clean_key = " ".join(str(key).strip().split())
    if not clean_key:
        return
    with _FILE_LOCK:
        profile = _load_json(_PROFILE_PATH, {})
        if not isinstance(profile, dict):
            profile = {}
        profile[clean_key] = value
        profile["last_updated"] = datetime.datetime.now().isoformat()
        _save_json(_PROFILE_PATH, profile)


def set_user_name(name: str) -> None:
    clean = " ".join(str(name).strip().split())
    if clean:
        update_user_profile("user_name", clean)


def add_interest(interest: str) -> None:
    clean = " ".join(str(interest).strip().split())
    if not clean:
        return
    with _FILE_LOCK:
        profile = _load_json(_PROFILE_PATH, {})
        if not isinstance(profile, dict):
            profile = {}
        interests = list(profile.get("interests") or [])
        if clean.lower() not in {str(x).lower() for x in interests}:
            interests.append(clean)
            profile["interests"] = interests
            profile["last_updated"] = datetime.datetime.now().isoformat()
            _save_json(_PROFILE_PATH, profile)


def set_preference(key: str, value: Any) -> None:
    clean_key = " ".join(str(key).strip().split())
    if not clean_key:
        return
    with _FILE_LOCK:
        profile = _load_json(_PROFILE_PATH, {})
        if not isinstance(profile, dict):
            profile = {}
        prefs = dict(profile.get("preferences") or {})
        prefs[clean_key] = value
        profile["preferences"] = prefs
        profile["last_updated"] = datetime.datetime.now().isoformat()
        _save_json(_PROFILE_PATH, profile)


def set_relationship(person: str, relation: str) -> None:
    clean_person = " ".join(str(person).strip().split())
    clean_rel = " ".join(str(relation).strip().split())
    if not clean_person or not clean_rel:
        return
    with _FILE_LOCK:
        profile = _load_json(_PROFILE_PATH, {})
        if not isinstance(profile, dict):
            profile = {}
        rels = dict(profile.get("relationships") or {})
        rels[clean_person] = clean_rel
        profile["relationships"] = rels
        profile["last_updated"] = datetime.datetime.now().isoformat()
        _save_json(_PROFILE_PATH, profile)


def clear_profile() -> None:
    with _FILE_LOCK:
        _save_json(
            _PROFILE_PATH,
            {
                "user_name": None,
                "interests": [],
                "preferences": {},
                "relationships": {},
                "recurring_topics": [],
                "last_updated": datetime.datetime.now().isoformat(),
            },
        )


# --- Learnings Management ---

def get_learnings() -> list[str]:
    with _FILE_LOCK:
        data = _load_json(_LEARNINGS_PATH, {})
        rules = data.get("rules", []) if isinstance(data, dict) else []
        return list(rules)


def record_learning(rule: str) -> bool:
    """Record a behavioral correction or preference, deduplicated and bounded."""
    clean = " ".join(str(rule).strip().split())
    if len(clean) < 4:
        return False
    clean = clean[:220]

    with _FILE_LOCK:
        data = _load_json(_LEARNINGS_PATH, {})
        if not isinstance(data, dict):
            data = {}
        rules: list[str] = list(data.get("rules") or [])
        if clean.lower() in {r.lower() for r in rules}:
            return False
        rules.append(clean)
        if len(rules) > _MAX_LEARNING_RULES:
            rules = rules[-_MAX_LEARNING_RULES:]
        data["rules"] = rules
        data["last_updated"] = datetime.datetime.now().isoformat()
        _save_json(_LEARNINGS_PATH, data)
        print(f"[Brain Persona] Recorded new learning: {clean}")
        return True


def clear_learnings() -> int:
    """Clear all recorded behavioral rules and return how many were removed."""
    with _FILE_LOCK:
        data = _load_json(_LEARNINGS_PATH, {})
        prev = len(data.get("rules", [])) if isinstance(data, dict) else 0
        _save_json(
            _LEARNINGS_PATH,
            {"rules": [], "last_updated": datetime.datetime.now().isoformat()},
        )
        return prev
