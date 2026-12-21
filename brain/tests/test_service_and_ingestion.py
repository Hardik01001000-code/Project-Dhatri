"""Tests for service entrypoint (listen/vision -> speak output), inbox ingestion, and scheduler."""

from __future__ import annotations

import io
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pymupdf
from fastapi.testclient import TestClient
from PIL import Image

from brain.cloud_thinker import CloudResult
from brain.config import BrainConfig
from brain.core import DhatriEngine
from brain.db import BrainDatabase
from brain.google_sync import GoogleSyncClient
from brain.ingestion import InboxIngestionService
from brain.local_clerk import ClerkExtraction, ExtractedAction
from brain.main import create_app
from brain.router import format_for_speak
from brain.scheduler import BrainScheduler


def _make_config(tmp_path: Path) -> BrainConfig:
    inbox = tmp_path / "Dhatri_Inbox"
    return BrainConfig(
        project_root=tmp_path,
        brain_dir=tmp_path / "brain",
        db_path=tmp_path / "brain" / "dhatri.db",
        inbox_dir=inbox,
        processed_dir=inbox / "processed",
        credentials_path=tmp_path / "missing_creds.json",
        token_path=tmp_path / "missing_token.json",
        gemini_api_key="dummy-key",
        enable_toast_notifications=True,
        master_guard_enabled=False,
    )


def test_service_entrypoint_handles_listen_and_vision_and_formats_speak_text(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    db = BrainDatabase(cfg.db_path)

    local_clerk = MagicMock()
    local_clerk.is_available.return_value = True
    local_clerk.list_models.return_value = ["qwen3.5:2b", "nomic-embed-text"]
    local_clerk.embed.return_value = None
    local_clerk.extract_intent_and_actions.return_value = ClerkExtraction(
        route="LOCAL_MEMORY_READ", actions=[]
    )
    local_clerk.answer_local.return_value = (
        "## Visual Summary\n- I see **Hardik** and a `coffee cup`. "
        "More info at [local](https://example.com/secret)."
    )

    cloud_thinker = MagicMock()
    cloud_thinker.is_configured.return_value = True
    cloud_thinker.ask.return_value = CloudResult(
        text="### Decorators\n**Python** decorators wrap `functions`! See https://docs.python.org",
        model="gemini-4-hydrogen",
    )

    engine = DhatriEngine(
        config=cfg,
        db=db,
        local_clerk=local_clerk,
        cloud_thinker=cloud_thinker,
        google_sync=GoogleSyncClient(cfg),
        start_background=False,
    )
    try:
        client = TestClient(create_app(engine))

        # 1. Listen microservice input
        resp_listen = client.post("/listen", json={"text": "/ask Explain Python decorators"})
        assert resp_listen.status_code == 200
        data_l = resp_listen.json()
        assert data_l["source"] == "cloud"
        assert "#" not in data_l["spoken_text"]
        assert "*" not in data_l["spoken_text"]
        assert "`" not in data_l["spoken_text"]
        assert "https://" not in data_l["spoken_text"]

        # 2. Vision microservice payload (must stay 100% local, never touch CloudThinker)
        cloud_thinker.ask.reset_mock()
        resp_vision = client.post(
            "/vision",
            json={
                "text": "Who is in front of me?",
                "visual_context": {
                    "recognized_faces": ["Hardik"],
                    "detected_objects": ["cup"],
                    "object_counts": {"cup": 1},
                },
            },
        )
        assert resp_vision.status_code == 200
        data_v = resp_vision.json()
        assert data_v["source"] == "local"
        assert "Hardik" in data_v["spoken_text"]
        assert "#" not in data_v["spoken_text"]
        assert "https://" not in data_v["spoken_text"]
        cloud_thinker.ask.assert_not_called()

        # 3. Streaming API compatibility with BrainThread
        chunks = list(engine.process_prompt_stream("/ask Explain Python decorators"))
        assert len(chunks) >= 1
        assert "https://" not in "".join(chunks)
    finally:
        engine.shutdown()


def test_inbox_ingestion_processes_txt_pdf_png_offline_and_moves_files(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    cfg.ensure_directories()
    db = BrainDatabase(cfg.db_path)

    local_clerk = MagicMock()
    local_clerk.embed.return_value = None
    local_clerk.describe_image.return_value = "Screenshot shows invoice number INV-904"
    local_clerk.extract_intent_and_actions.side_effect = [
        ClerkExtraction(
            route="LOCAL_MEMORY_WRITE",
            actions=[ExtractedAction(type="fact", title="wifi_pass", content="GuestWiFi2026")],
        ),
        ClerkExtraction(
            route="LOCAL_MEMORY_WRITE",
            actions=[ExtractedAction(type="fact", title="pdf_note", content="Quarterly budget approved")],
        ),
        ClerkExtraction(
            route="LOCAL_MEMORY_WRITE",
            actions=[ExtractedAction(type="fact", title="invoice_ref", content="INV-904")],
        ),
    ]

    txt_file = cfg.inbox_dir / "wifi.txt"
    txt_file.write_text("Guest WiFi password is GuestWiFi2026", encoding="utf-8")

    pdf_file = cfg.inbox_dir / "budget.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Quarterly budget approved for Q4.")
    doc.save(str(pdf_file))
    doc.close()

    png_file = cfg.inbox_dir / "receipt.png"
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=(10, 100, 200)).save(buf, format="PNG")
    png_file.write_bytes(buf.getvalue())

    try:
        ingestion = InboxIngestionService(cfg, db, local_clerk)
        results = ingestion.scan_existing()

        assert len(results) == 3
        assert not txt_file.exists()
        assert not pdf_file.exists()
        assert not png_file.exists()
        assert (cfg.processed_dir / "wifi.txt").is_file()
        assert (cfg.processed_dir / "budget.pdf").is_file()
        assert (cfg.processed_dir / "receipt.png").is_file()

        facts = db.list_facts()
        assert len(facts) == 3
    finally:
        db.close()


def test_scheduler_polls_due_reminders_with_toast_and_speak(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    db = BrainDatabase(cfg.db_path)
    try:
        due_time = datetime.now().astimezone() - timedelta(minutes=1)
        db.add_reminder(title="Take vitamins", trigger_at=due_time, notes="With water")

        spoken_msgs: list[str] = []
        toasts: list[tuple[str, str]] = []
        sched = BrainScheduler(
            cfg,
            db,
            speak_callback=spoken_msgs.append,
            toast_sender=lambda t, m: toasts.append((t, m)) or True,
        )
        fired = sched.poll_once()
        assert len(fired) == 1
        assert len(toasts) == 1
        assert "Take vitamins" in toasts[0][0]
        assert len(spoken_msgs) == 1
        assert "Take vitamins" in spoken_msgs[0]

        # One-time reminder marked done
        assert db.list_reminders(status="pending") == []
        assert len(db.list_reminders(status="done")) == 1
    finally:
        db.close()


def test_format_for_speak_strips_raw_json_markdown_and_urls() -> None:
    assert format_for_speak('{"route": "LOCAL_REMINDER"}') == "Done."
    cleaned = format_for_speak("# Title\n- **Bold** item with `code` and https://evil.test/a")
    assert "#" not in cleaned
    assert "*" not in cleaned
    assert "`" not in cleaned
    assert "https://" not in cleaned
    assert "Bold item with code" in cleaned


def test_local_clerk_embed_pins_cpu_to_preserve_vram(tmp_path: Path) -> None:
    from unittest.mock import MagicMock
    from brain.config import BrainConfig
    from brain.local_clerk import LocalClerk

    cfg = BrainConfig(
        db_path=tmp_path / "dhatri.db",
        inbox_dir=tmp_path / "inbox",
        processed_dir=tmp_path / "inbox" / "processed",
    )
    mock_http = MagicMock()
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"embeddings": [[0.1, 0.2, 0.3]]}
    mock_resp.raise_for_status.return_value = None
    mock_http.post.return_value = mock_resp

    clerk = LocalClerk(cfg)
    clerk._client.close()
    clerk._client = mock_http
    try:
        vec = clerk.embed("hello world")
    finally:
        clerk._client = MagicMock()
    assert vec == [0.1, 0.2, 0.3]
    _, kwargs = mock_http.post.call_args
    assert kwargs["json"]["options"] == {"num_gpu": 0}
    assert kwargs["json"]["keep_alive"] == "30s"


def test_brain_thread_stop_does_not_raise_type_error() -> None:
    from PyQt6.QtWidgets import QApplication
    from gui.threads.brain_thread import BrainThread

    app = QApplication.instance() or QApplication([])
    assert app is not None
    thread = BrainThread()
    thread.stop()
