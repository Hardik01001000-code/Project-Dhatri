"""Dhatri Brain Core Engine.

Orchestrates all brain subsystems:
- Hardware-aware runtime governor (`brain.resource_manager`)
- Streaming Ollama client with cancellation & multi-round tools (`brain.ollama_client`)
- 3-tier memory (`brain.memory`: sliding window + ChromaDB + profile)
- Static KV-cache-friendly persona + behavioral learnings (`brain.persona`)
- Level-1 & optional Level-2 Vision integration (`brain.vision_bridge`)
- Stateful `<think>` filtering & code-safe TTS streaming (`brain.sentence_streamer`)
"""

from __future__ import annotations

import re
import threading
from typing import Any

from brain.memory import MemoryManager
from brain.ollama_client import DEFAULT_BASE_URL, DEFAULT_MODEL, OllamaClient
from brain.persona import (
    build_static_system_prompt,
    build_turn_context,
    get_learnings,
)
from brain.resource_manager import (
    RuntimePlan,
    get_hardware_snapshot,
    select_runtime_plan,
)
from brain.sentence_streamer import ThinkTagFilter, strip_think_tags
from brain.tools import execute_tool, get_tool_definitions
from brain.vision_bridge import (
    analyze_snapshot_with_vlm,
    get_visual_context_for_query,
    is_deep_visual_query,
    is_visual_query,
)

_PERSONAL_OR_META_RE = re.compile(
    r"\b(my\s+name|who\s+am\s+i|what\s+time|what\s+date|what\s+day|"
    r"system\s+diagnostics|device\s+status|your\s+capabilities)\b",
    re.IGNORECASE,
)

_ANALYTICAL_PATTERNS = (
    r"\bwhy\s+(is|does|do|did|are|was|were|would|should|can)\b",
    r"\bhow\s+(does|do|did|would|should|can|could|to)\b",
    r"\bcompare\b",
    r"\bdifference\s+between\b",
    r"\bpros?\s+and\s+cons?\b",
    r"\bwhat\s+if\b",
    r"\bshould\s+i\b",
    r"\bcalculate\b|\bcompute\b|\bsolve\b",
    r"\banalyze\b|\banalyse\b",
    r"\bdebug\b|\bfix\b.*\b(code|error|bug)\b",
)

_CREATIVE_PATTERNS = (
    r"\b(write|tell)\s+(me\s+)?a\s+(?:\w+\s+)?(story|poem|joke|song|haiku)\b",
    r"\bimagine\b|\bpretend\b",
    r"\bcreative\b|\bbrainstorm\b",
    r"\binvent\b|\bcome\s+up\s+with\b",
)

_FACTUAL_PATTERNS = (
    r"\bwho\s+(is|was|are|were|played|directed|created|founded|invented)\b",
    r"\bwhat\s+(is|was|are|were)\s+(the\s+)?(history|origin|capital|population|meaning|purpose|definition|speed|distance|height|age)\b",
    r"\bwhat\s+(is|was|are|were)\s+(?!this\b|that\b|there\b|here\b|it\b|my\b|your\b)[a-z]",
    r"\btell\s+me\s+about\s+[a-z]",
    r"\bfacts?\s+about\s+[a-z]",
    r"\bwhere\s+(is|was|are|were)\s+(?!my\b|your\b|the\s+camera\b)[a-z]",
    r"\bwhen\s+(was|did|is|will)\b",
    r"\bhow\s+(many|much|old|tall|far|long|big)\b",
    r"\bdefine\b",
    r"\bis\s+it\s+true\s+that\b",
    r"\bexplain\s+(?!how\s+to\b|why\s+my\b)(the|what|who)\b",
)

_TEMPERATURE_MAP = {
    "visual": 0.25,
    "factual": 0.1,
    "analytical": 0.3,
    "conversational": 0.55,
    "creative": 0.8,
}

_QUERY_DIRECTIVES = {
    "visual": (
        "[VISUAL QUERY: Answer using the visual context provided. "
        "Do NOT call search_wikipedia for what you see or who is in the room.]"
    ),
    "factual": (
        "[FACTUAL QUERY: The user is asking about a real-world person, entity, or topic. "
        "Prefer search_wikipedia if online and uncertain; never fabricate dates or statistics.]"
    ),
    "analytical": (
        "[ANALYTICAL QUERY: Think carefully step-by-step, break down parts, "
        "and show math or code reasoning clearly when helpful.]"
    ),
}


def classify_query(text: str) -> str:
    """Classify a prompt into visual, creative, factual, analytical, or conversational."""
    if not text or not text.strip():
        return "conversational"
    if is_visual_query(text):
        return "visual"
    if any(re.search(p, text, re.IGNORECASE) for p in _CREATIVE_PATTERNS):
        return "creative"
    if _PERSONAL_OR_META_RE.search(text):
        return "conversational"
    if any(re.search(p, text, re.IGNORECASE) for p in _ANALYTICAL_PATTERNS):
        return "analytical"
    if any(re.search(p, text, re.IGNORECASE) for p in _FACTUAL_PATTERNS):
        return "factual"
    return "conversational"


def is_factual_query(text: str) -> bool:
    """Backward-compatible helper: return True when classified as factual."""
    return classify_query(text) == "factual"


def _load_brain_config() -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "model": "auto",
        "preferred_model": "qwen2.5:3b",
        "fallback_model": "qwen3:1.7b",
        "ollama_url": DEFAULT_BASE_URL,
        "resource_profile": "auto",
        "num_ctx": 2048,
        "keep_alive": "2m",
        "thinking_mode": "auto",
        "max_conversation_turns": 10,
        "memory_enabled": True,
        "memory_top_k": 3,
        "offline_mode": False,
        "allow_vision_vlm": False,
        "vision_vlm_model": "moondream",
    }
    try:
        from config_manager import config

        section = config.config.get("brain", {})
        if isinstance(section, dict):
            defaults.update(section)
    except Exception:
        pass
    return defaults


class DhatriEngine:
    """Central reasoning engine coordinating LLM, memory, tools, and vision."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        memory: MemoryManager | None = None,
    ) -> None:
        print("[Brain] Initializing Dhatri Brain Engine...")
        self._cfg = _load_brain_config()
        if model is not None:
            self._cfg["model"] = model
        if base_url is not None:
            self._cfg["ollama_url"] = base_url

        self._lock = threading.Lock()
        self.last_plan: RuntimePlan | None = None

        self.memory = memory or MemoryManager(
            max_turns=int(self._cfg.get("max_conversation_turns", 10)),
            enabled=bool(self._cfg.get("memory_enabled", True)),
            offline_mode=bool(self._cfg.get("offline_mode", False)),
        )

        self.ollama = OllamaClient(
            model=str(self._cfg.get("model", DEFAULT_MODEL)),
            base_url=str(self._cfg.get("ollama_url", DEFAULT_BASE_URL)),
            tool_executor=self._execute_tool,
        )

        if self.ollama.is_available():
            models = self.ollama.list_models()
            print(f"[Brain] Ollama connected — available models: {models}")
        else:
            print(f"[Brain] WARNING: {self.ollama.last_error or 'Ollama unavailable'}")

        print("[Brain] Dhatri Brain Engine initialized.")

    @property
    def conversation_history(self) -> list[dict[str, str]]:
        """Backward-compatible accessor over Tier-1 MemoryManager history."""
        return self.memory.get_conversation_window()

    def reload_config(self) -> None:
        """Reload Brain settings from config_manager and propagate live."""
        cfg = _load_brain_config()
        with self._lock:
            self._cfg = cfg
            self.ollama.model = str(cfg.get("model", DEFAULT_MODEL))
            self.ollama.base_url = str(cfg.get("ollama_url", DEFAULT_BASE_URL)).rstrip("/")
            self.ollama.reset_availability()
            self.memory.configure(
                max_turns=int(cfg.get("max_conversation_turns", 10)),
                enabled=bool(cfg.get("memory_enabled", True)),
                offline_mode=bool(cfg.get("offline_mode", False)),
            )

    def _plan_runtime(self, query_type: str) -> RuntimePlan:
        with self._lock:
            cfg = dict(self._cfg)
        snapshot = get_hardware_snapshot()
        installed = self.ollama.list_models()
        ps_models = self.ollama.get_running_models() if installed else []
        plan = select_runtime_plan(
            cfg,
            snapshot,
            installed_models=installed,
            ollama_ps_models=ps_models,
            query_type=query_type,
            default_model=DEFAULT_MODEL,
        )
        self.last_plan = plan
        return plan

    def _build_messages(
        self,
        user_text: str,
        query_type: str,
        plan: RuntimePlan,
        cancel_event: threading.Event | None = None,
    ) -> list[dict[str, Any]]:
        """Assemble KV-cache-friendly messages with static system prefix and volatile turn context."""
        static_system = build_static_system_prompt()
        is_vis = query_type == "visual"

        visual_ctx = get_visual_context_for_query(is_visual=is_vis)
        if (
            is_vis
            and bool(self._cfg.get("allow_vision_vlm", False))
            and is_deep_visual_query(user_text)
        ):
            vlm_obs = analyze_snapshot_with_vlm(
                self.ollama,
                user_text,
                vlm_model=str(self._cfg.get("vision_vlm_model", "moondream")),
                active_text_model=plan.model,
                cancel_event=cancel_event,
            )
            if vlm_obs:
                visual_ctx = f"{visual_ctx}\n{vlm_obs}" if visual_ctx else vlm_obs

        memory_ctx = None
        if bool(self._cfg.get("memory_enabled", True)) and query_type != "visual":
            top_k = int(self._cfg.get("memory_top_k", 3))
            memory_ctx = self.memory.get_memory_context(user_text, top_k=top_k)

        directive = _QUERY_DIRECTIVES.get(query_type)
        if query_type == "factual" and bool(self._cfg.get("offline_mode", False)):
            directive = (
                "[FACTUAL QUERY (OFFLINE MODE): Answer only with facts you are sure of. "
                "Do not fabricate dates, statistics, or biographical details.]"
            )

        turn_context = build_turn_context(
            visual_context=visual_ctx,
            memory_context=memory_ctx,
            directive=directive,
            include_time=True,
        )

        messages: list[dict[str, Any]] = [{"role": "system", "content": static_system}]
        window = self.memory.get_conversation_window()
        if len(window) > 1:
            messages.extend(window[:-1])

        user_content = f"{turn_context}\n\n[USER MESSAGE]\n{user_text}" if turn_context else user_text
        messages.append({"role": "user", "content": user_content})
        return messages

    def process_prompt_stream(
        self,
        text: str,
        cancel_event: threading.Event | None = None,
    ):
        """Stream clean visible response tokens with memory, tools, and cancellation."""
        if not text or not text.strip():
            return
        if cancel_event and cancel_event.is_set():
            return

        text = text.strip()
        query_type = classify_query(text)
        temperature = _TEMPERATURE_MAP.get(query_type, 0.55)
        offline_mode = bool(self._cfg.get("offline_mode", False))

        self.memory.add_user_message(text)
        plan = self._plan_runtime(query_type)
        messages = self._build_messages(text, query_type, plan, cancel_event=cancel_event)
        tools = get_tool_definitions(offline_mode=offline_mode)

        options: dict[str, Any] = {
            "num_ctx": plan.num_ctx,
            "num_predict": plan.num_predict,
        }
        if plan.num_thread is not None:
            options["num_thread"] = plan.num_thread

        think_filter = ThinkTagFilter()
        visible_chunks: list[str] = []
        errored = False

        try:
            for raw_token in self.ollama.chat_stream(
                messages,
                tools=tools,
                temperature=temperature,
                model=plan.model,
                options=options,
                keep_alive=plan.keep_alive,
                think=plan.think,
                cancel_event=cancel_event,
            ):
                if cancel_event and cancel_event.is_set():
                    self.memory.pop_last_user_if_unanswered()
                    return
                vis, _ = think_filter.feed(raw_token)
                if vis:
                    visible_chunks.append(vis)
                    yield vis

            rem_vis, _ = think_filter.flush()
            if rem_vis:
                visible_chunks.append(rem_vis)
                yield rem_vis
        except Exception as exc:
            errored = True
            err_msg = f"I encountered an error: {exc}"
            visible_chunks = [err_msg]
            yield err_msg

        if cancel_event and cancel_event.is_set():
            self.memory.pop_last_user_if_unanswered()
            return

        final_reply = strip_think_tags("".join(visible_chunks)).strip()
        if final_reply and not errored:
            self.memory.add_assistant_message(final_reply)
            self.memory.save_interaction_async(text, final_reply)
        else:
            self.memory.pop_last_user_if_unanswered()

    def process_prompt(self, text: str) -> str:
        """Synchronous prompt processing returning the complete clean response."""
        return "".join(self.process_prompt_stream(text))

    def _execute_tool(self, name: str, arguments: dict[str, Any]) -> str:
        if name == "search_wikipedia" and isinstance(arguments, dict):
            args = dict(arguments)
            args.setdefault("offline", bool(self._cfg.get("offline_mode", False)))
            return execute_tool(name, args)
        return execute_tool(name, arguments)

    def clear_conversation(self) -> None:
        """Clear active Tier-1 session window while preserving Tier-2/Tier-3 memory."""
        self.memory.clear_conversation()

    def get_diagnostics(self) -> dict[str, Any]:
        """Return comprehensive Brain, Ollama, VRAM, and Memory diagnostics."""
        avail = self.ollama.is_available()
        ps_models = self.ollama.get_running_models() if avail else []
        ollama_vram_mb = round(
            sum(float(m.get("size_vram", 0) or 0) for m in ps_models) / (1024.0 * 1024.0),
            1,
        )
        ollama_ram_mb = round(
            sum(
                max(0.0, float(m.get("size", 0) or 0) - float(m.get("size_vram", 0) or 0))
                for m in ps_models
            )
            / (1024.0 * 1024.0),
            1,
        )
        snap = get_hardware_snapshot()
        active_model = (
            ps_models[0].get("name")
            if ps_models
            else (self.last_plan.model if self.last_plan else self.ollama.model)
        )
        return {
            "model": active_model,
            "configured_model": self._cfg.get("model", "auto"),
            "resource_profile": (
                self.last_plan.profile
                if self.last_plan
                else self._cfg.get("resource_profile", "auto")
            ),
            "ollama_available": avail,
            "ollama_error": self.ollama.last_error,
            "ollama_url": self.ollama.base_url,
            "installed_models": self.ollama.list_models() if avail else [],
            "ollama_vram_mb": ollama_vram_mb,
            "ollama_ram_mb": ollama_ram_mb,
            "vram_free_mb": snap.vram_free_mb,
            "vram_total_mb": snap.vram_total_mb,
            "ram_free_mb": snap.ram_free_mb,
            "active_session_turns": len(self.memory.get_conversation_window()),
            "memory_stats": self.memory.get_stats(),
            "learnings_count": len(get_learnings()),
            "offline_mode": bool(self._cfg.get("offline_mode", False)),
            "vision_active": snap.vision_active,
        }

    def shutdown(self) -> None:
        """Clean shutdown flushing background memory writes and closing HTTP pool."""
        self.memory.shutdown()
        self.ollama.close()
        print("[Brain] Dhatri Brain Engine shut down.")


# --- Module-level singleton and backward-compatible API ---

_engine: DhatriEngine | None = None
_engine_lock = threading.Lock()


def _get_engine() -> DhatriEngine:
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = DhatriEngine()
        return _engine


def process_prompt(text: str) -> str:
    """Module-level synchronous interface."""
    return _get_engine().process_prompt(text)


def process_prompt_stream(text: str):
    """Module-level streaming interface."""
    yield from _get_engine().process_prompt_stream(text)


def clear_conversation() -> None:
    """Clear the current conversation window."""
    if _engine is not None:
        _engine.clear_conversation()


def get_engine() -> DhatriEngine:
    """Get the brain engine singleton."""
    return _get_engine()
