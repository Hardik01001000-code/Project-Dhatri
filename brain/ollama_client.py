"""Ollama LLM Client for Dhatri Brain.

Provides streaming chat inference via the Ollama REST API with:
- TTL-based health checking (automatic recovery when Ollama starts later)
- Multi-round native tool calling and argument-safe dispatch
- Hardware-tuned `options`, `keep_alive`, and Qwen3 `think` parameter support
- Socket-level stream cancellation (`cancel_event`) for instant barge-in
- Live `/api/tags` and `/api/ps` inspection + explicit model unload / VLM queries
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable

from brain.resource_manager import match_installed_model

DEFAULT_MODEL = "qwen3:4b"
DEFAULT_BASE_URL = "http://127.0.0.1:11434"
MAX_TOOL_ROUNDS = 3

_AVAIL_OK_TTL_SEC = 15.0
_AVAIL_FAIL_TTL_SEC = 5.0


class OllamaClient:
    """Thread-safe streaming HTTP client for the Ollama REST API."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        tool_executor: Callable[[str, dict[str, Any]], str] | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._tool_executor = tool_executor
        self._lock = threading.Lock()
        self._client = None
        self._available: bool | None = None
        self._avail_checked_at: float = 0.0
        self._installed_models: list[str] = []
        self.last_error: str | None = None

    def _get_client(self):
        with self._lock:
            if self._client is None:
                import httpx

                self._client = httpx.Client(
                    timeout=httpx.Timeout(connect=5.0, read=120.0, write=10.0, pool=5.0)
                )
            return self._client

    def reset_availability(self) -> None:
        """Invalidate the cached availability check immediately."""
        with self._lock:
            self._available = None
            self._avail_checked_at = 0.0

    def list_models(self, force_refresh: bool = False) -> list[str]:
        """Return installed Ollama model names from `/api/tags`."""
        with self._lock:
            if (
                not force_refresh
                and self._installed_models
                and (time.monotonic() - self._avail_checked_at) < _AVAIL_OK_TTL_SEC
            ):
                return list(self._installed_models)

        try:
            client = self._get_client()
            resp = client.get(f"{self.base_url}/api/tags", timeout=3.0)
            if resp.status_code != 200:
                with self._lock:
                    self.last_error = f"Ollama returned HTTP {resp.status_code}"
                return []
            data = resp.json()
            models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
            with self._lock:
                self._installed_models = models
                self._avail_checked_at = time.monotonic()
                self.last_error = None
            return list(models)
        except Exception as exc:
            with self._lock:
                self.last_error = str(exc)
            return []

    def get_running_models(self) -> list[dict[str, Any]]:
        """Query Ollama `/api/ps` for currently VRAM/RAM-resident models."""
        try:
            client = self._get_client()
            resp = client.get(f"{self.base_url}/api/ps", timeout=2.5)
            if resp.status_code != 200:
                return []
            data = resp.json()
            return list(data.get("models", []))
        except Exception:
            return []

    def is_available(self, force_refresh: bool = False) -> bool:
        """Check whether Ollama is reachable and has a usable model (TTL-cached)."""
        now = time.monotonic()
        with self._lock:
            if not force_refresh and self._available is not None:
                ttl = _AVAIL_OK_TTL_SEC if self._available else _AVAIL_FAIL_TTL_SEC
                if (now - self._avail_checked_at) < ttl:
                    return self._available

        try:
            client = self._get_client()
            resp = client.get(f"{self.base_url}/api/tags", timeout=3.0)
            if resp.status_code != 200:
                with self._lock:
                    self._available = False
                    self._avail_checked_at = time.monotonic()
                    self.last_error = f"HTTP {resp.status_code}"
                return False

            data = resp.json()
            models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]

            if self.model.strip().lower() == "auto":
                ok = len(models) > 0
            else:
                ok = match_installed_model(self.model, models) is not None

            with self._lock:
                self._installed_models = models
                self._available = ok
                self._avail_checked_at = time.monotonic()
                self.last_error = (
                    None
                    if ok
                    else (
                        "No Ollama models installed."
                        if not models
                        else f"Configured model '{self.model}' not found in {models}."
                    )
                )
            return ok
        except Exception as exc:
            with self._lock:
                self._available = False
                self._avail_checked_at = time.monotonic()
                self.last_error = str(exc)
            return False

    def unload_model(self, model: str | None = None) -> bool:
        """Ask Ollama to immediately unload a model from VRAM (`keep_alive: 0`)."""
        target = model or self.model
        if not target or target.lower() == "auto":
            running = self.get_running_models()
            if not running:
                return True
            target = running[0].get("name", "")
        if not target:
            return False

        try:
            client = self._get_client()
            resp = client.post(
                f"{self.base_url}/api/generate",
                json={"model": target, "keep_alive": 0, "prompt": ""},
                timeout=5.0,
            )
            return resp.status_code == 200
        except Exception:
            return False

    def chat_vision_once(
        self,
        model: str,
        prompt: str,
        image_b64: str,
        keep_alive: str | int = 0,
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Run a single non-streaming VLM snapshot query against Ollama `/api/chat`."""
        if cancel_event and cancel_event.is_set():
            return ""
        client = self._get_client()
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt, "images": [image_b64]}],
            "stream": False,
            "keep_alive": keep_alive,
            "options": {"temperature": 0.2, "num_predict": 220},
        }
        resp = client.post(f"{self.base_url}/api/chat", json=payload, timeout=45.0)
        if resp.status_code != 200:
            raise RuntimeError(f"Vision model HTTP {resp.status_code}: {resp.text[:200]}")
        data = resp.json()
        return str(data.get("message", {}).get("content", "")).strip()

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.7,
        model: str | None = None,
        options: dict[str, Any] | None = None,
        keep_alive: str | int | None = None,
        think: bool | None = None,
        cancel_event: threading.Event | None = None,
        on_thinking: Callable[[str], None] | None = None,
    ):
        """Stream a chat response from Ollama with multi-round tool calls and cancellation."""
        active_model = model or self.model
        if not self.is_available():
            hint_model = (
                "qwen2.5:3b" if active_model.lower() == "auto" else active_model
            )
            yield "I'm sorry, I can't process your request right now. "
            yield "The Ollama LLM service is not running or has no matching model loaded. "
            yield f"Please start Ollama and run: ollama pull {hint_model}"
            return

        if active_model.lower() == "auto":
            installed = self.list_models()
            if not installed:
                yield "No Ollama models are installed yet. Please pull a model first."
                return
            active_model = installed[0]

        working_messages = [dict(m) for m in messages]

        for round_idx in range(MAX_TOOL_ROUNDS + 1):
            if cancel_event and cancel_event.is_set():
                return

            use_tools = tools if (tools and round_idx < MAX_TOOL_ROUNDS) else None
            accumulated_content = ""
            tool_calls: list[dict[str, Any]] = []

            try:
                for token, thinking_tok, tc in self._stream_single_round(
                    working_messages,
                    use_tools,
                    model=active_model,
                    temperature=temperature,
                    options=options,
                    keep_alive=keep_alive,
                    think=think,
                    cancel_event=cancel_event,
                ):
                    if cancel_event and cancel_event.is_set():
                        return
                    if thinking_tok and on_thinking:
                        on_thinking(thinking_tok)
                    if token:
                        accumulated_content += token
                        yield token
                    if tc:
                        tool_calls.extend(tc)
            except Exception as exc:
                if cancel_event and cancel_event.is_set():
                    return
                self.reset_availability()
                yield f"\n\nI encountered an error while generating a response: {exc}"
                return

            if not tool_calls:
                return

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": accumulated_content,
                "tool_calls": tool_calls,
            }
            working_messages.append(assistant_msg)

            for tc in tool_calls:
                if cancel_event and cancel_event.is_set():
                    return
                func_info = tc.get("function", {})
                func_name = func_info.get("name", "")
                func_args = func_info.get("arguments", {})
                if isinstance(func_args, str):
                    try:
                        func_args = json.loads(func_args)
                    except json.JSONDecodeError:
                        func_args = {}
                if not isinstance(func_args, dict):
                    func_args = {}

                if self._tool_executor:
                    result = self._tool_executor(func_name, func_args)
                else:
                    result = f"Error: No tool executor configured for '{func_name}'"

                working_messages.append(
                    {
                        "role": "tool",
                        "tool_name": func_name,
                        "content": str(result),
                    }
                )

    def _build_chat_payload(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        temperature: float,
        options: dict[str, Any] | None,
        keep_alive: str | int | None,
        think: bool | None,
    ) -> dict[str, Any]:
        merged_options: dict[str, Any] = {
            "temperature": temperature,
            "num_ctx": 2048,
            "top_p": 0.9,
            "top_k": 40,
            "repeat_penalty": 1.15,
            "num_predict": 512,
        }
        if options:
            for k, v in options.items():
                if v is not None:
                    merged_options[k] = v

        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": merged_options,
        }
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        if think is not None:
            payload["think"] = bool(think)
        if tools:
            payload["tools"] = tools
        return payload

    def _stream_single_round(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        model: str,
        temperature: float = 0.7,
        options: dict[str, Any] | None = None,
        keep_alive: str | int | None = None,
        think: bool | None = None,
        cancel_event: threading.Event | None = None,
    ):
        """Execute a single streaming `/api/chat` round with optional `think` fallback."""
        client = self._get_client()
        payload = self._build_chat_payload(
            model, messages, tools, temperature, options, keep_alive, think
        )

        retry_without_think = False
        with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as response:
            if response.status_code == 400 and "think" in payload:
                err_body = response.read().decode("utf-8", errors="replace")
                if "think" in err_body.lower():
                    retry_without_think = True
                else:
                    raise RuntimeError(f"Ollama returned HTTP 400: {err_body}")
            elif response.status_code != 200:
                err_body = response.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"Ollama returned HTTP {response.status_code}: {err_body}")
            else:
                yield from self._parse_ndjson_stream(response, cancel_event)

        if retry_without_think:
            payload.pop("think", None)
            yield from self._stream_payload(client, payload, cancel_event)

    def _stream_payload(self, client, payload: dict[str, Any], cancel_event: threading.Event | None):
        with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as response:
            if response.status_code != 200:
                err_body = response.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"Ollama returned HTTP {response.status_code}: {err_body}")
            yield from self._parse_ndjson_stream(response, cancel_event)

    @staticmethod
    def _parse_ndjson_stream(response, cancel_event: threading.Event | None):
        for line in response.iter_lines():
            if cancel_event and cancel_event.is_set():
                return
            if not line:
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError:
                continue

            msg = chunk.get("message", {})
            token = msg.get("content", "")
            thinking_tok = msg.get("thinking", "")
            tc = msg.get("tool_calls", [])
            yield (token, thinking_tok, tc)

            if chunk.get("done", False):
                return

    def chat_sync(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> str:
        """Synchronous chat helper accumulating all streamed tokens."""
        return "".join(self.chat_stream(messages, tools))

    def close(self) -> None:
        """Close the underlying httpx client cleanly."""
        with self._lock:
            if self._client is not None:
                try:
                    self._client.close()
                except Exception:
                    pass
                self._client = None
