"""Tests for CloudThinker using official `google-genai` SDK & 429 fallback."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from google.genai import errors as genai_errors

from brain.cloud_thinker import CloudThinker
from brain.config import BrainConfig


def _make_config(tmp_path: Path) -> BrainConfig:
    inbox = tmp_path / "Dhatri_Inbox"
    return BrainConfig(
        project_root=tmp_path,
        brain_dir=tmp_path / "brain",
        db_path=tmp_path / "brain" / "dhatri.db",
        inbox_dir=inbox,
        processed_dir=inbox / "processed",
        gemini_api_key="dummy-key",
    )


def test_cloud_thinker_falls_back_on_429_quota_error(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    mock_client = MagicMock()

    err_429 = genai_errors.APIError(
        429,
        {"error": {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}},
    )
    mock_client.models.generate_content.side_effect = [
        err_429,
        SimpleNamespace(text="Photosynthesis converts light energy into chemical energy."),
    ]

    thinker = CloudThinker(cfg, client=mock_client)
    result = thinker.ask("How does photosynthesis work?")

    assert result.fallback_used is True
    assert result.model == "gemini-3.5-flash-lite"
    assert "Photosynthesis" in result.text

    calls = mock_client.models.generate_content.call_args_list
    assert len(calls) == 2
    assert calls[0].kwargs["model"] == "gemini-4-hydrogen"
    assert calls[1].kwargs["model"] == "gemini-3.5-flash-lite"
    # Verify stateless single prompt only
    assert calls[0].kwargs["contents"] == "How does photosynthesis work?"


def test_cloud_thinker_propagates_non_429_errors(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    mock_client = MagicMock()
    err_400 = genai_errors.APIError(
        400,
        {"error": {"code": 400, "message": "Bad request", "status": "INVALID_ARGUMENT"}},
    )
    mock_client.models.generate_content.side_effect = err_400

    thinker = CloudThinker(cfg, client=mock_client)
    with pytest.raises(genai_errors.APIError):
        thinker.ask("Explain Python")
    assert mock_client.models.generate_content.call_count == 1


def test_cloud_thinker_falls_back_on_503_unavailable(tmp_path: Path) -> None:
    from types import SimpleNamespace

    cfg = _make_config(tmp_path)
    mock_client = MagicMock()
    err_503 = genai_errors.ServerError(
        503,
        {
            "error": {
                "code": 503,
                "message": "This model is currently experiencing high demand.",
                "status": "UNAVAILABLE",
            }
        },
    )
    mock_client.models.generate_content.side_effect = [
        err_503,
        SimpleNamespace(text="Fallback answer after 503.", candidates=[]),
    ]

    thinker = CloudThinker(cfg, client=mock_client)
    res = thinker.ask("Explain how black holes form")
    assert res.model == "gemini-3.5-flash-lite"
    assert res.fallback_used is True
    assert "Fallback answer" in res.text
    assert mock_client.models.generate_content.call_count == 2
