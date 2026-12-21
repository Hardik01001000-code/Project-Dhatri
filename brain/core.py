"""Dhatri Split-Brain Core Engine (`DhatriEngine` & streaming compatibility API)."""

from __future__ import annotations

import base64
import re
import threading
from typing import Any, Callable, Iterator

from brain.cloud_thinker import CloudThinker
from brain.config import BrainConfig, load_config
from brain.db import BrainDatabase
from brain.google_sync import GoogleSyncClient
from brain.ingestion import InboxIngestionService
from brain.local_clerk import LocalClerk
from brain.master_guard import MasterGuard
from brain.memory import MemoryManager
from brain.ollama_client import OllamaClient
from brain.router import BrainResponse, SplitBrainRouter
from brain.scheduler import BrainScheduler
from brain.vision_bridge import (
    _format_broadcast_data,
    capture_snapshot_base64,
    get_visual_context_for_query,
    is_visual_query,
)


def classify_query(text: str) -> str:
    """Lightweight classification helper kept for compatibility."""
    low = (text or "").strip().lower()
    if low.startswith("/remind"):
        return "reminder"
    if low.startswith("/save"):
        return "memory_write"
    if low.startswith("/ask"):
        return "cloud"
    return "conversational"


def is_factual_query(text: str) -> bool:
    """Compatibility helper indicating potential general-knowledge query."""
    low = (text or "").strip().lower()
    return low.startswith("/ask") or low.startswith(("what is", "who is", "explain", "how does"))


def _read_offline_mode_flag() -> bool:
    try:
        from config_manager import config as shared_config

        return bool(shared_config.get("brain", "offline_mode", False))
    except Exception:
        return False


class DhatriEngine:
    """Orchestrates Split-Brain (LocalClerk + CloudThinker), DB, Ingestion, Sync & Scheduler."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        memory: MemoryManager | None = None,
        *,
        config: BrainConfig | None = None,
        db: BrainDatabase | None = None,
        local_clerk: LocalClerk | None = None,
        cloud_thinker: CloudThinker | None = None,
        google_sync: GoogleSyncClient | None = None,
        ingestion: InboxIngestionService | None = None,
        scheduler: BrainScheduler | None = None,
        master_guard: MasterGuard | None = None,
        start_background: bool = True,
        speak_callback: Callable[[str], None] | None = None,
    ) -> None:
        cfg = config or load_config()
        if model or base_url:
            cfg = BrainConfig(
                **{
                    **cfg.__dict__,
                    "local_model": model or cfg.local_model,
                    "ollama_base_url": (base_url or cfg.ollama_base_url).rstrip("/"),
                }
            )
        self.config = cfg
        self.db = db or BrainDatabase(cfg.db_path, embed_dim=cfg.embed_dim)
        self.local_clerk = local_clerk or LocalClerk(cfg)
        self.cloud_thinker = cloud_thinker or CloudThinker(cfg)
        self.google_sync = google_sync or GoogleSyncClient(cfg)

        self.master_guard = master_guard or MasterGuard(cfg)
        self.memory = memory or MemoryManager(db=self.db)
        self.ollama = OllamaClient(
            model=cfg.local_model,
            base_url=cfg.ollama_base_url,
            clerk=self.local_clerk,
        )
        self.scheduler = scheduler or BrainScheduler(
            cfg,
            self.db,
            speak_callback=speak_callback,
            can_announce_callback=self.master_guard.can_announce_reminders,
        )
        if hasattr(self.scheduler, "set_can_announce_callback"):
            self.scheduler.set_can_announce_callback(
                self.master_guard.can_announce_reminders
            )
        self.router = SplitBrainRouter(
            config=cfg,
            db=self.db,
            local_clerk=self.local_clerk,
            cloud_thinker=self.cloud_thinker,
            google_sync=self.google_sync,
            master_guard=self.master_guard,
            on_master_authorized=self._on_master_authorized,
        )
        self.ingestion = ingestion or InboxIngestionService(cfg, self.db, self.local_clerk)
        self.offline_mode = _read_offline_mode_flag()
        self._background_started = False
        self._startup_thread: threading.Thread | None = None
        self._seed_master_fact()

        if start_background:
            self.start_background_services()

    def _seed_master_fact(self) -> None:
        master_name = (self.config.master_name or "").strip()
        if master_name:
            try:
                self.db.upsert_fact("master_name", master_name, category="identity")
            except Exception:
                pass

    def _on_master_authorized(self) -> None:
        if self.scheduler.get_deferred_count() > 0:
            threading.Thread(
                target=self.scheduler.flush_if_authorized,
                daemon=True,
                name="dhatri-reminder-flush",
            ).start()

    def _warmup_and_start_ingestion(self) -> None:
        try:
            self.local_clerk.ensure_running()
            self.ingestion.start(scan_on_start=True)
        except Exception as exc:
            print(f"[Brain Core] Background warmup warning: {exc}")

    def start_background_services(self) -> None:
        if self._background_started:
            return
        self._background_started = True
        self.scheduler.start()
        self._startup_thread = threading.Thread(
            target=self._warmup_and_start_ingestion,
            daemon=True,
            name="dhatri-brain-warmup",
        )
        self._startup_thread.start()

    def set_reminder_callback(self, callback: Callable[[str], None] | None) -> None:
        self.scheduler.set_speak_callback(callback)

    @property
    def conversation_history(self) -> list[dict[str, str]]:
        return self.memory.get_conversation_window()

    def reload_config(self) -> None:
        self.offline_mode = _read_offline_mode_flag()
        self.local_clerk.reset_availability()
        fresh = load_config(db_path=self.config.db_path, inbox_dir=self.config.inbox_dir)
        self.config = BrainConfig(
            **{
                **self.config.__dict__,
                "master_guard_enabled": fresh.master_guard_enabled,
                "master_name": fresh.master_name,
                "master_face_label": fresh.master_face_label,
                "master_password_hash": fresh.master_password_hash,
                "master_unlock_ttl_seconds": fresh.master_unlock_ttl_seconds,
                "master_room_override_ttl_seconds": fresh.master_room_override_ttl_seconds,
                "master_block_multi_person": fresh.master_block_multi_person,
                "master_min_face_similarity": fresh.master_min_face_similarity,
            }
        )
        self.router.config = self.config
        self.master_guard.reload_config(self.config)
        self._seed_master_fact()

    def _record_response_history(
        self,
        original_text: str,
        response: BrainResponse,
    ) -> None:
        if response.metadata.get("ephemeral_no_history"):
            return
        if response.source != "local" or not response.spoken_text:
            return
        scope = str(response.metadata.get("history_scope") or "master")
        prompt_to_store = str(response.metadata.get("replayed_prompt") or original_text)
        self.memory.append_turn(prompt_to_store, response.spoken_text, scope=scope)

    def unlock_and_replay(
        self,
        raw_password: str,
        *,
        allow_others: bool | None = None,
        keep_unlocked: bool = False,
    ) -> BrainResponse:
        """Verify owner password, unlock requested scope, and replay any pending request."""
        response = self.router.unlock_and_replay(
            raw_password,
            allow_others=allow_others,
            keep_unlocked=keep_unlocked,
            master_history=self.memory.get_conversation_window(scope="master"),
        )
        self._record_response_history("", response)
        return response

    def lock_master(self) -> None:
        self.master_guard.lock()
        self.router.clear_pending_confirmation()
        self.router.clear_pending_password_challenge()
        self.router._last_authorized = False

    def has_pending_password_challenge(self) -> bool:
        return self.router.has_pending_password_challenge()

    def clear_pending_password_challenge(self) -> None:
        self.router.clear_pending_password_challenge()

    def get_identity_status(self) -> dict[str, Any]:
        return self.master_guard.get_status_dict(
            queued_reminders=self.scheduler.get_deferred_count(),
            pending_challenge=self.router.has_pending_password_challenge(),
        )

    def process_input(
        self,
        text: str = "",
        *,
        source: str = "text",
        image_bytes: bytes | None = None,
        image_b64: str | None = None,
        visual_context: dict[str, Any] | str | None = None,
    ) -> BrainResponse:
        """Process text, `listen` transcripts, or `vision` payloads and return clean response."""
        resolved_b64 = image_b64
        if resolved_b64 is None and image_bytes is not None:
            resolved_b64 = base64.b64encode(image_bytes).decode("ascii")

        verdict = self.master_guard.evaluate()
        resolved_visual: str | None = None
        effective_source = source
        if isinstance(visual_context, dict):
            resolved_visual = _format_broadcast_data(visual_context)
        elif isinstance(visual_context, str) and visual_context.strip():
            resolved_visual = visual_context.strip()
        elif verdict.is_master_authorized and (
            source == "vision"
            or (is_visual_query(text) and not text.lstrip().lower().startswith("/ask"))
        ):
            resolved_visual, vis_state = get_visual_context_for_query(True)
            if vis_state in ("offline", "stale") and resolved_b64 is None:
                return BrainResponse(
                    spoken_text=(
                        "Vision is currently off, so I cannot see through your camera right now. "
                        "You can turn Vision on from the header bar or press Control Shift V."
                    ),
                    route="VISION_OFFLINE",
                    source="local",
                    model=self.config.local_model,
                )
            effective_source = "vision"
            if resolved_b64 is None:
                resolved_b64 = capture_snapshot_base64()

        response = self.router.handle_input(
            text,
            source=effective_source,
            image_b64=resolved_b64,
            visual_context=resolved_visual,
            history=self.memory.get_conversation_window(scope="master"),
            guest_history=self.memory.get_conversation_window(scope="guest"),
            offline_mode=self.offline_mode,
        )
        self._record_response_history(text, response)
        return response

    def process_prompt(self, text: str) -> str:
        """Synchronous prompt processor returning clean speakable plain text."""
        return self.process_input(text, source="text").spoken_text

    def process_prompt_stream(
        self,
        text: str,
        cancel_event: threading.Event | None = None,
        *,
        source: str = "text",
    ) -> Iterator[str]:
        """Yield clean speakable sentences/chunks for BrainThread -> SpeakThread pipelining."""
        if cancel_event and cancel_event.is_set():
            return
        response = self.process_input(text, source=source)
        if cancel_event and cancel_event.is_set():
            return
        spoken = (response.spoken_text or "").strip()
        if not spoken:
            return
        for part in re.split(r"(?<=[.!?])\s+", spoken):
            if cancel_event and cancel_event.is_set():
                return
            piece = part.strip()
            if piece:
                yield piece + " "

    def clear_conversation(self) -> None:
        self.memory.clear_conversation(scope="all")
        self.router.clear_pending_confirmation()
        self.router.clear_pending_password_challenge()

    def get_diagnostics(self) -> dict[str, Any]:
        mem_stats = self.memory.get_stats()
        ollama_ok = self.local_clerk.is_available()
        vram_mb = 0.0
        ram_mb = 0.0
        if ollama_ok:
            for item in self.local_clerk.get_running_models():
                vram_b = float(item.get("size_vram") or 0.0)
                total_b = float(item.get("size") or 0.0)
                vram_mb += vram_b / (1024.0 * 1024.0)
                ram_mb += max(0.0, total_b - vram_b) / (1024.0 * 1024.0)
        return {
            "model": self.config.local_model,
            "configured_model": self.config.local_model,
            "embed_model": self.config.embed_model,
            "cloud_primary": self.config.cloud_primary_model,
            "cloud_fallback": self.config.cloud_fallback_model,
            "cloud_configured": self.cloud_thinker.is_configured(),
            "google_sync_configured": self.google_sync.is_configured(),
            "resource_profile": "split-brain",
            "ollama_available": ollama_ok,
            "ollama_managed": self.local_clerk.is_managed_running(),
            "ollama_error": self.local_clerk.last_error,
            "ollama_url": self.config.ollama_base_url,
            "installed_models": self.local_clerk.list_models() if ollama_ok else [],
            "ollama_vram_mb": round(vram_mb, 1),
            "ollama_ram_mb": round(ram_mb, 1),
            "active_session_turns": len(self.memory.get_conversation_window()) // 2,
            "memory_stats": mem_stats,
            "learnings_count": int(mem_stats.get("facts_count", 0)),
            "pending_reminders": int(mem_stats.get("pending_reminders_count", 0)),
            "vec_enabled": bool(mem_stats.get("vec_enabled", False)),
            "offline_mode": self.offline_mode,
            "queued_reminders_count": self.scheduler.get_deferred_count(),
            "master_guard": self.get_identity_status(),
        }

    def shutdown(self) -> None:
        if self._startup_thread is not None and self._startup_thread.is_alive():
            self._startup_thread.join(timeout=2.0)
        self.scheduler.stop()
        self.ingestion.stop()
        self.memory.shutdown()
        self.local_clerk.close()
        self.db.close()


_engine: DhatriEngine | None = None
_engine_lock = threading.Lock()


def _get_engine() -> DhatriEngine:
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = DhatriEngine()
        return _engine


def process_prompt(text: str) -> str:
    return _get_engine().process_prompt(text)


def process_prompt_stream(text: str):
    yield from _get_engine().process_prompt_stream(text)


def clear_conversation() -> None:
    if _engine is not None:
        _engine.clear_conversation()


def get_engine() -> DhatriEngine:
    return _get_engine()
