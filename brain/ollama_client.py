"""Ollama client compatibility facade for SettingsDialog and Diagnostics."""

from __future__ import annotations

from typing import Any

from brain.config import BrainConfig, load_config
from brain.local_clerk import LocalClerk

DEFAULT_MODEL = "qwen3.5:2b"
DEFAULT_BASE_URL = "http://127.0.0.1:11434"


class OllamaClient:
    """Compatibility wrapper backed by LocalClerk's offline Ollama REST client."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        clerk: LocalClerk | None = None,
        **_kwargs: Any,
    ) -> None:
        if clerk is not None:
            self._clerk = clerk
            self._owns_clerk = False
        else:
            cfg = load_config()
            if base_url:
                cfg = BrainConfig(
                    **{
                        **cfg.__dict__,
                        "ollama_base_url": base_url.rstrip("/"),
                        "local_model": model or cfg.local_model,
                    }
                )
            self._clerk = LocalClerk(cfg)
            self._owns_clerk = True
        self.model = model or self._clerk.local_model
        self.base_url = self._clerk.base_url

    @property
    def last_error(self) -> str | None:
        return self._clerk.last_error

    def is_available(self, force_refresh: bool = False) -> bool:
        return self._clerk.is_available(force_refresh=force_refresh)

    def list_models(self, force_refresh: bool = False) -> list[str]:
        return self._clerk.list_models(force_refresh=force_refresh)

    def get_running_models(self) -> list[dict[str, Any]]:
        return self._clerk.get_running_models()

    def reset_availability(self) -> None:
        self._clerk.reset_availability()

    def close(self) -> None:
        if self._owns_clerk:
            self._clerk.close()
