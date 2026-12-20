"""Cloud Thinker: Air-gapped, stateless Gemini client via official `google-genai` SDK."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from brain.config import BrainConfig


_CLOUD_SYSTEM_INSTRUCTION = (
    "You are answering a general-knowledge question with no user memory or personal context. "
    "The user may write in English, Telugu, Tenglish, Hindi, Hinglish, or modern Gen-Z/internet slang; "
    "understand the intent natively and respond concisely in clear, natural, speakable English plain text. "
    "Do NOT use markdown formatting (#, *, **, `, _), bullet symbols, raw JSON, or URLs."
)


@dataclass(frozen=True)
class CloudResult:
    """Result returned by CloudThinker."""

    text: str
    model: str
    fallback_used: bool = False


def is_quota_or_429_error(exc: Exception) -> bool:
    """Return True if an exception represents HTTP 429, 503 overload, or quota exhaustion."""
    code = getattr(exc, "code", None)
    status_code = getattr(exc, "status_code", None)
    if code in (429, 503) or status_code in (429, 503):
        return True
    if isinstance(exc, genai_errors.APIError) and getattr(exc, "code", None) in (429, 503):
        return True
    msg = str(exc).upper()
    return any(
        marker in msg
        for marker in ("429", "503", "RESOURCE_EXHAUSTED", "QUOTA", "UNAVAILABLE")
    )


def _extract_response_text(response: Any) -> str:
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()
    candidates = getattr(response, "candidates", None) or []
    for cand in candidates:
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        chunks = [str(getattr(p, "text", "")) for p in parts if getattr(p, "text", None)]
        if chunks:
            return "".join(chunks).strip()
    return ""


class CloudThinker:
    """Stateless, memory-free Gemini client using official `google-genai` SDK."""

    def __init__(
        self,
        config: BrainConfig,
        *,
        client: Any | None = None,
    ) -> None:
        self.config = config
        self.primary_model = config.cloud_primary_model
        self.fallback_model = config.cloud_fallback_model
        self.api_key = config.gemini_api_key
        self._client = client

    def is_configured(self) -> bool:
        return bool(self._client is not None or (self.api_key and self.api_key.strip()))

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.api_key or not self.api_key.strip():
            raise RuntimeError(
                "GEMINI_API_KEY is not configured in .env for cloud requests."
            )
        http_options = genai_types.HttpOptions(
            timeout=15000,
            retry_options=genai_types.HttpRetryOptions(
                attempts=2,
                initial_delay=0.5,
                max_delay=2.0,
            ),
        )
        self._client = genai.Client(
            api_key=self.api_key.strip(),
            http_options=http_options,
        )
        return self._client

    def _generate_once(self, client: Any, model: str, question: str) -> str:
        gen_config = genai_types.GenerateContentConfig(
            system_instruction=_CLOUD_SYSTEM_INSTRUCTION,
            temperature=0.3,
        )
        response = client.models.generate_content(
            model=model,
            contents=question,
            config=gen_config,
        )
        return _extract_response_text(response)

    def ask(self, question: str) -> CloudResult:
        """Send a strictly stateless single prompt to Gemini with 429 fallback."""
        clean_question = (question or "").strip()
        if not clean_question:
            raise ValueError("Cloud question must not be empty.")

        client = self._get_client()
        try:
            text = self._generate_once(client, self.primary_model, clean_question)
            return CloudResult(text=text, model=self.primary_model, fallback_used=False)
        except Exception as exc:
            if not is_quota_or_429_error(exc):
                raise
            text = self._generate_once(client, self.fallback_model, clean_question)
            return CloudResult(text=text, model=self.fallback_model, fallback_used=True)
