"""Tests for silent Ollama auto-start, recovery, and clean shutdown in LocalClerk."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx

from brain.config import BrainConfig
from brain.local_clerk import LocalClerk, is_local_ollama_url, resolve_ollama_executable


def _make_config(
    tmp_path: Path,
    *,
    auto_start: bool = True,
    ollama_url: str = "http://127.0.0.1:11434",
    ollama_binary: str = "",
) -> BrainConfig:
    inbox = tmp_path / "Dhatri_Inbox"
    return BrainConfig(
        project_root=tmp_path,
        brain_dir=tmp_path / "brain",
        db_path=tmp_path / "brain" / "dhatri.db",
        inbox_dir=inbox,
        processed_dir=inbox / "processed",
        auto_start_ollama=auto_start,
        ollama_startup_timeout_sec=2.0,
        ollama_base_url=ollama_url,
        ollama_binary=ollama_binary,
    )


def test_is_local_ollama_url_and_executable_resolution(tmp_path: Path) -> None:
    assert is_local_ollama_url("http://127.0.0.1:11434") is True
    assert is_local_ollama_url("http://localhost:11434") is True
    assert is_local_ollama_url("http://192.168.1.42:11434") is False

    fake_exe = tmp_path / "ollama.exe"
    fake_exe.write_bytes(b"stub")
    assert resolve_ollama_executable(str(fake_exe)) == str(fake_exe)


def test_ensure_running_skips_spawn_when_ollama_already_active(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    clerk = LocalClerk(cfg)
    try:
        clerk._client = MagicMock()
        clerk._client.get.return_value = SimpleNamespace(status_code=200)

        with patch("brain.local_clerk.subprocess.Popen") as popen_mock:
            assert clerk.ensure_running() is True
            popen_mock.assert_not_called()
            assert clerk.is_managed_running() is False
    finally:
        clerk.close()


def test_ensure_running_spawns_silently_and_closes_only_managed_process(tmp_path: Path) -> None:
    fake_exe = tmp_path / "ollama.exe"
    fake_exe.write_bytes(b"stub")
    cfg = _make_config(tmp_path, ollama_binary=str(fake_exe))
    clerk = LocalClerk(cfg)

    fake_proc = MagicMock()
    fake_proc.poll.return_value = None

    clerk._client = MagicMock()
    # First two /api/tags checks (before spawn) raise ConnectError; after spawn return 200
    clerk._client.get.side_effect = [
        httpx.ConnectError("down"),
        httpx.ConnectError("down"),
        SimpleNamespace(status_code=200),
    ]

    with patch("brain.local_clerk.subprocess.Popen", return_value=fake_proc) as popen_mock:
        assert clerk.ensure_running() is True
        popen_mock.assert_called_once()
        cmd = popen_mock.call_args.args[0]
        assert cmd == [str(fake_exe), "serve"]
        assert clerk.is_managed_running() is True

    clerk.close()
    fake_proc.terminate.assert_called_once()
    assert clerk.is_managed_running() is False


def test_ensure_running_respects_disabled_flag_and_remote_url(tmp_path: Path) -> None:
    cfg_disabled = _make_config(tmp_path, auto_start=False)
    clerk_disabled = LocalClerk(cfg_disabled)
    clerk_disabled._client = MagicMock()
    clerk_disabled._client.get.side_effect = httpx.ConnectError("down")
    with patch("brain.local_clerk.subprocess.Popen") as popen_mock:
        assert clerk_disabled.ensure_running() is False
        popen_mock.assert_not_called()
    clerk_disabled.close()

    cfg_remote = _make_config(tmp_path, auto_start=True, ollama_url="http://10.0.0.5:11434")
    clerk_remote = LocalClerk(cfg_remote)
    clerk_remote._client = MagicMock()
    clerk_remote._client.get.side_effect = httpx.ConnectError("down")
    with patch("brain.local_clerk.subprocess.Popen") as popen_mock:
        assert clerk_remote.ensure_running() is False
        popen_mock.assert_not_called()
    clerk_remote.close()


def test_embed_recovers_via_autostart_on_connect_error(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    clerk = LocalClerk(cfg)
    try:
        mock_ok = MagicMock()
        mock_ok.status_code = 200
        mock_ok.json.return_value = {"embeddings": [[0.25, 0.75]]}
        clerk._client = MagicMock()
        clerk._client.post.side_effect = [httpx.ConnectError("down"), mock_ok]

        with patch.object(clerk, "ensure_running", return_value=True) as ensure_mock:
            vec = clerk.embed("hello")
            assert vec == [0.25, 0.75]
            ensure_mock.assert_called_once()
    finally:
        clerk.close()
