"""Memory compatibility manager backed by `brain/db.py` + RAM sliding window."""

from __future__ import annotations

from typing import Any

from brain.config import load_config
from brain.db import BrainDatabase


class MemoryManager:
    """Bridges GUI Settings/Diagnostics calls to `BrainDatabase` and local turn history."""

    def __init__(
        self,
        max_turns: int = 10,
        db: BrainDatabase | None = None,
        **_kwargs: Any,
    ) -> None:
        self._max_turns = max(1, int(max_turns))
        self._conversation_history: list[dict[str, str]] = []
        self._guest_conversation_history: list[dict[str, str]] = []
        self._db = db
        self._owns_db = False

    def _window_for(self, scope: str) -> list[dict[str, str]]:
        return (
            self._guest_conversation_history
            if scope == "guest"
            else self._conversation_history
        )

    def _ensure_db(self) -> BrainDatabase:
        if self._db is None:
            cfg = load_config()
            self._db = BrainDatabase(cfg.db_path, embed_dim=cfg.embed_dim)
            self._owns_db = True
        return self._db

    def append_turn(
        self,
        user_text: str,
        assistant_text: str,
        *,
        scope: str = "master",
    ) -> None:
        window = self._window_for(scope)
        if user_text:
            window.append({"role": "user", "content": user_text})
        if assistant_text:
            window.append({"role": "assistant", "content": assistant_text})
        max_msgs = self._max_turns * 2
        if len(window) > max_msgs:
            del window[:-max_msgs]

    def get_conversation_window(self, *, scope: str = "master") -> list[dict[str, str]]:
        return list(self._window_for(scope))

    def clear_conversation(self, *, scope: str = "all") -> None:
        if scope in ("all", "master"):
            self._conversation_history.clear()
        if scope in ("all", "guest"):
            self._guest_conversation_history.clear()

    def clear_episodic_memory(self) -> int:
        return self._ensure_db().clear_memories()

    def get_stats(self) -> dict[str, Any]:
        db_stats = self._ensure_db().get_stats()
        total_items = int(db_stats["facts_count"]) + int(db_stats["ephemeral_count"])
        return {
            "enabled": True,
            "conversation_window_size": len(self._conversation_history),
            "max_window_turns": self._max_turns,
            "chromadb_available": False,
            "sqlite_vec_available": bool(db_stats["vec_enabled"]),
            "episodic_memory_count": total_items,
            **db_stats,
        }

    def shutdown(self) -> None:
        if self._owns_db and self._db is not None:
            self._db.close()
            self._db = None
