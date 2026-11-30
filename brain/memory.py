"""3-Tier Long-Term Memory System for Dhatri.

Tier 1: Working Context Memory (Thread-safe RAM sliding window of recent turns)
Tier 2: Episodic Semantic Memory (Persistent ChromaDB vector store, async writes)
Tier 3: Structured Entity/Profile Store (delegated to brain/persona.py)
"""

from __future__ import annotations

import datetime
import os
import threading
from concurrent.futures import ThreadPoolExecutor

from brain.sentence_streamer import strip_think_tags

_BRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
_CHROMA_DIR = os.path.join(_BRAIN_DIR, "data", "chroma")
_MAX_CONVERSATION_TURNS = 10
_MAX_COSINE_DISTANCE = 0.78

_TRIVIAL_QUERIES = frozenset(
    {
        "hi",
        "hello",
        "hey",
        "ok",
        "okay",
        "yes",
        "no",
        "thanks",
        "thank you",
        "bye",
        "goodbye",
        "good morning",
        "good afternoon",
        "good evening",
        "good night",
    }
)

_ERROR_PREFIXES = (
    "i'm sorry, i can't process your request right now",
    "i encountered an error",
    "no ollama models are installed",
    "the ollama llm service is not running",
)


def _has_local_chroma_onnx_cache() -> bool:
    """Return True if ChromaDB's default ONNX embedding model is cached locally."""
    cache_dir = os.path.expanduser("~/.cache/chroma/onnx_models")
    if not os.path.isdir(cache_dir):
        return False
    for _, _, files in os.walk(cache_dir):
        if any(f.endswith(".onnx") for f in files):
            return True
    return False


def _is_error_or_trivial_turn(user_input: str, assistant_response: str) -> bool:
    u_clean = (user_input or "").strip().lower().rstrip(".!?")
    a_clean = strip_think_tags(assistant_response or "").strip()
    if not u_clean or not a_clean:
        return True
    a_low = a_clean.lower()
    if any(a_low.startswith(prefix) for prefix in _ERROR_PREFIXES):
        return True
    if u_clean in _TRIVIAL_QUERIES and len(a_clean) < 120:
        return True
    return len(u_clean) < 3 and len(a_clean) < 25


class MemoryManager:
    """Manages Tier 1 (sliding window) and Tier 2 (ChromaDB) memory thread-safely."""

    def __init__(
        self,
        max_turns: int = _MAX_CONVERSATION_TURNS,
        chroma_dir: str | None = None,
        enabled: bool = True,
        offline_mode: bool = False,
    ) -> None:
        self._max_turns = max(1, int(max_turns))
        self._chroma_dir = chroma_dir or _CHROMA_DIR
        self._enabled = bool(enabled)
        self._offline_mode = bool(offline_mode)
        self._lock = threading.RLock()
        self._conversation_history: list[dict[str, str]] = []
        self._chroma_client = None
        self._chroma_collection = None
        self._chroma_available = False
        self._interaction_counter = 0
        self._last_saved_pair: tuple[str, str] | None = None
        self._write_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="dhatri-mem"
        )

        if self._enabled:
            self._init_chromadb()

    def configure(
        self,
        max_turns: int | None = None,
        enabled: bool | None = None,
        offline_mode: bool | None = None,
    ) -> None:
        """Update runtime memory settings dynamically."""
        with self._lock:
            if max_turns is not None:
                self._max_turns = max(1, int(max_turns))
                self._trim_window()
            if offline_mode is not None:
                self._offline_mode = bool(offline_mode)
            if enabled is not None and bool(enabled) != self._enabled:
                self._enabled = bool(enabled)
                if self._enabled and not self._chroma_available:
                    self._init_chromadb()
                elif not self._enabled:
                    self._chroma_available = False

    def _init_chromadb(self) -> None:
        """Initialize ChromaDB persistent vector store if safe to do so."""
        if self._offline_mode and not _has_local_chroma_onnx_cache():
            print(
                "[Brain Memory] Offline mode active and local Chroma ONNX cache missing "
                "— continuing with sliding window + profile memory only."
            )
            self._chroma_available = False
            return

        try:
            import chromadb

            os.makedirs(self._chroma_dir, exist_ok=True)
            self._chroma_client = chromadb.PersistentClient(path=self._chroma_dir)
            self._chroma_collection = self._chroma_client.get_or_create_collection(
                name="dhatri_episodic_memory",
                metadata={"hnsw:space": "cosine"},
            )
            self._chroma_available = True
            count = self._chroma_collection.count()
            print(f"[Brain Memory] ChromaDB initialized — {count} memories stored.")
        except Exception as exc:
            print(f"[Brain Memory] ChromaDB initialization failed (non-critical): {exc}")
            self._chroma_available = False

    # --- Tier 1: Sliding Window ---

    def get_conversation_window(self) -> list[dict[str, str]]:
        """Return a thread-safe copy of the recent conversation history."""
        with self._lock:
            return [dict(m) for m in self._conversation_history]

    def add_user_message(self, text: str) -> None:
        with self._lock:
            self._conversation_history.append({"role": "user", "content": text})
            self._trim_window()

    def add_assistant_message(self, text: str) -> None:
        clean = strip_think_tags(text)
        if not clean:
            return
        with self._lock:
            self._conversation_history.append({"role": "assistant", "content": clean})
            self._trim_window()

    def pop_last_user_if_unanswered(self) -> None:
        """Remove a trailing user message if generation was cancelled before replying."""
        with self._lock:
            if (
                self._conversation_history
                and self._conversation_history[-1].get("role") == "user"
            ):
                self._conversation_history.pop()

    def _trim_window(self) -> None:
        max_messages = self._max_turns * 2
        if len(self._conversation_history) > max_messages:
            self._conversation_history = self._conversation_history[-max_messages:]

    # --- Tier 2: Episodic Semantic Memory (ChromaDB) ---

    def save_interaction_async(self, user_input: str, assistant_response: str) -> None:
        """Schedule background persistence to ChromaDB without blocking the caller."""
        if not self._enabled or not self._chroma_available:
            return
        if _is_error_or_trivial_turn(user_input, assistant_response):
            return
        self._write_executor.submit(self.save_interaction, user_input, assistant_response)

    def save_interaction(self, user_input: str, assistant_response: str) -> bool:
        """Persist a clean conversation exchange to ChromaDB."""
        if not self._enabled or not self._chroma_available or not self._chroma_collection:
            return False

        clean_reply = strip_think_tags(assistant_response)
        if _is_error_or_trivial_turn(user_input, clean_reply):
            return False

        pair = (user_input.strip(), clean_reply)
        with self._lock:
            if self._last_saved_pair == pair:
                return False
            self._last_saved_pair = pair
            self._interaction_counter += 1
            counter = self._interaction_counter

        try:
            timestamp = datetime.datetime.now().isoformat()
            doc_id = f"interaction_{timestamp}_{counter}"
            combined = f"User: {pair[0]}\nDhatri: {pair[1][:1200]}"
            with self._lock:
                if not self._chroma_collection:
                    return False
                self._chroma_collection.add(
                    documents=[combined],
                    metadatas=[
                        {
                            "timestamp": timestamp,
                            "user_input": pair[0][:500],
                            "type": "conversation",
                        }
                    ],
                    ids=[doc_id],
                )
            return True
        except Exception as exc:
            print(f"[Brain Memory] Error saving interaction to ChromaDB: {exc}")
            return False

    def retrieve_relevant_memories(self, query: str, top_k: int = 3) -> list[str]:
        """Retrieve relevant past interactions while excluding trivial/duplicate turns."""
        if not self._enabled or not self._chroma_available or not self._chroma_collection:
            return []

        q_clean = (query or "").strip()
        if not q_clean:
            return []
        if q_clean.lower().rstrip(".!?") in _TRIVIAL_QUERIES:
            return []

        try:
            with self._lock:
                if not self._chroma_collection:
                    return []
                total = self._chroma_collection.count()
                if total == 0:
                    return []
                recent_texts = {
                    m.get("content", "").strip()
                    for m in self._conversation_history[-8:]
                }
                results = self._chroma_collection.query(
                    query_texts=[q_clean],
                    n_results=min(max(1, top_k) + 2, total),
                )

            documents = results.get("documents", [[]])[0]
            distances = results.get("distances", [[]])[0]

            relevant: list[str] = []
            for doc, dist in zip(documents, distances):
                if dist >= _MAX_COSINE_DISTANCE:
                    continue
                # Skip snippets already sitting in the active Tier-1 window
                first_line = doc.split("\n", 1)[0]
                user_part = first_line.removeprefix("User: ").strip()
                if user_part and user_part in recent_texts:
                    continue
                relevant.append(doc)
                if len(relevant) >= top_k:
                    break
            return relevant
        except Exception as exc:
            print(f"[Brain Memory] Error retrieving memories: {exc}")
            return []

    def get_memory_context(self, query: str, top_k: int = 3) -> str | None:
        """Retrieve and format relevant episodic memories for prompt injection."""
        memories = self.retrieve_relevant_memories(query, top_k=top_k)
        if not memories:
            return None
        formatted = "\n---\n".join(memories)
        if len(formatted) > 1400:
            formatted = formatted[:1400].rsplit(" ", 1)[0] + "..."
        return (
            "[RELEVANT PAST MEMORIES — Previous conversations that may help]\n"
            + formatted
        )

    # --- Session Management ---

    def clear_conversation(self) -> None:
        """Clear Tier 1 session history while keeping Tier 2 episodic memory."""
        with self._lock:
            self._conversation_history.clear()

    def clear_episodic_memory(self) -> int:
        """Delete all stored episodic memories from ChromaDB and return removed count."""
        with self._lock:
            if not self._chroma_available or not self._chroma_client:
                return 0
            try:
                count = self._chroma_collection.count() if self._chroma_collection else 0
                self._chroma_client.delete_collection(name="dhatri_episodic_memory")
                self._chroma_collection = self._chroma_client.get_or_create_collection(
                    name="dhatri_episodic_memory",
                    metadata={"hnsw:space": "cosine"},
                )
                self._last_saved_pair = None
                return count
            except Exception as exc:
                print(f"[Brain Memory] Error clearing episodic memory: {exc}")
                return 0

    def get_stats(self) -> dict:
        """Return memory subsystem diagnostics."""
        with self._lock:
            stats = {
                "enabled": self._enabled,
                "conversation_window_size": len(self._conversation_history),
                "max_window_turns": self._max_turns,
                "chromadb_available": self._chroma_available,
                "episodic_memory_count": 0,
            }
            if self._chroma_available and self._chroma_collection:
                try:
                    stats["episodic_memory_count"] = self._chroma_collection.count()
                except Exception:
                    pass
            return stats

    def shutdown(self) -> None:
        """Flush pending background memory writes on shutdown."""
        self._write_executor.shutdown(wait=True)
