"""Tests for 0 ms prefixes, Fail-Closed Privacy Firewall, Router, and Google Sync."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

from brain.cloud_thinker import CloudResult
from brain.config import BrainConfig
from brain.db import BrainDatabase
from brain.google_sync import GoogleSyncClient
from brain.local_clerk import ClerkExtraction, ExtractedAction
from brain.router import SplitBrainRouter


def _make_config(tmp_path: Path) -> BrainConfig:
    inbox = tmp_path / "Dhatri_Inbox"
    return BrainConfig(
        project_root=tmp_path,
        brain_dir=tmp_path / "brain",
        db_path=tmp_path / "brain" / "dhatri.db",
        inbox_dir=inbox,
        processed_dir=inbox / "processed",
        credentials_path=tmp_path / "missing_credentials.json",
        token_path=tmp_path / "missing_token.json",
        gemini_api_key="test-key",
        enable_toast_notifications=False,
        master_guard_enabled=False,
    )


def test_privacy_firewall_blocks_personal_triggers_and_fact_entities(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    db = BrainDatabase(cfg.db_path)
    try:
        db.upsert_fact("dog_name", "Bruno", category="personal")

        local_clerk = MagicMock()
        local_clerk.embed.return_value = None
        local_clerk.answer_local.return_value = "Bruno is doing great."
        local_clerk.extract_intent_and_actions.return_value = ClerkExtraction(
            route="CLOUD_GEMINI",
            actions=[],
        )

        cloud_thinker = MagicMock()
        cloud_thinker.is_configured.return_value = True
        cloud_thinker.ask.return_value = CloudResult(text="Cloud reply", model="gemini-4-hydrogen")

        google_sync = GoogleSyncClient(cfg)
        router = SplitBrainRouter(cfg, db, local_clerk, cloud_thinker, google_sync)

        # 1. Trigger phrases blocked even with /ask
        for blocked_prompt in (
            "/ask What is on my schedule tomorrow?",
            "/ask remind me about dentist",
            "Tell me about Bruno",
        ):
            res = router.handle_input(blocked_prompt)
            assert res.confirmation_required is True
            assert res.route == "FIREWALL_BLOCKED"
            assert "keep local" in res.spoken_text.lower()
            cloud_thinker.ask.assert_not_called()

        # 2. Confirm "keep local" -> stays strictly offline
        local_res = router.handle_input("keep local")
        assert local_res.source == "local"
        cloud_thinker.ask.assert_not_called()

        # 2b. Block again and confirm "send to gemini" -> stateless prompt only
        res2 = router.handle_input("/ask Tell me about Bruno")
        assert res2.confirmation_required is True
        cloud_res = router.handle_input("send to gemini")
        assert cloud_res.source == "cloud"
        assert cloud_res.route == "CLOUD_GEMINI_CONFIRMED"
        cloud_thinker.ask.assert_called_once_with("Tell me about Bruno")
        cloud_thinker.ask.reset_mock()

        # 3. Clean general question via /ask -> 0 ms bypass of LocalClerk extraction -> reaches CloudThinker
        local_clerk.extract_intent_and_actions.reset_mock()
        clean_res = router.handle_input("/ask How does photosynthesis work?")
        assert clean_res.source == "cloud"
        assert clean_res.spoken_text == "Cloud reply"
        local_clerk.extract_intent_and_actions.assert_not_called()
        cloud_thinker.ask.assert_called_once_with("How does photosynthesis work?")
    finally:
        db.close()


def test_manual_prefixes_and_conflict_warning_and_hashtag_local(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    db = BrainDatabase(cfg.db_path)
    try:
        tz = datetime.now().astimezone().tzinfo
        t1 = datetime(2026, 12, 8, 14, 0, tzinfo=tz).isoformat()
        t2 = datetime(2026, 12, 8, 14, 15, tzinfo=tz).isoformat()

        local_clerk = MagicMock()
        local_clerk.embed.return_value = None
        local_clerk.extract_intent_and_actions.side_effect = [
            ClerkExtraction(
                route="LOCAL_REMINDER",
                actions=[
                    ExtractedAction(
                        type="reminder",
                        title="Sync Meeting",
                        content="Sprint planning",
                        trigger_at=t1,
                        sync_to_google=True,
                    )
                ],
            ),
            ClerkExtraction(
                route="LOCAL_REMINDER",
                actions=[
                    ExtractedAction(
                        type="reminder",
                        title="Dentist",
                        content="Cleaning",
                        trigger_at=t2,
                        sync_to_google=True,
                    )
                ],
            ),
        ]
        local_clerk.answer_local.return_value = "You have 2 pending reminders."

        cloud_thinker = MagicMock()
        cal_mock = MagicMock()
        cal_mock.events.return_value.insert.return_value.execute.return_value = {"id": "gcal_123"}
        tasks_mock = MagicMock()
        google_sync = GoogleSyncClient(cfg, calendar_service=cal_mock, tasks_service=tasks_mock)

        router = SplitBrainRouter(cfg, db, local_clerk, cloud_thinker, google_sync)

        r1 = router.handle_input("/remind Sprint planning at 2pm")
        assert r1.route == "LOCAL_REMINDER"
        assert r1.conflicts == []
        assert r1.actions[0]["google_synced"] is True
        assert r1.actions[0]["google_target"] == "calendar"
        assert r1.actions[0]["google_event_id"] == "gcal_123"

        # #local suppresses Google Sync AND conflict warning is emitted while saving both
        r2 = router.handle_input("/remind Dentist at 2:15pm #local")
        assert len(r2.conflicts) == 1
        assert "warning" in r2.spoken_text.lower()
        assert "sync meeting" in r2.spoken_text.lower()
        assert r2.actions[0]["google_synced"] is False
        assert cal_mock.events.return_value.insert.call_count == 1

        # /local bypasses LLM classifier (0ms) and answers locally
        local_clerk.extract_intent_and_actions.reset_mock()
        r3 = router.handle_input("/local What reminders do I have?")
        assert r3.source == "local"
        local_clerk.extract_intent_and_actions.assert_not_called()
        cloud_thinker.ask.assert_not_called()
    finally:
        db.close()


def test_google_sync_runs_cleanly_when_credentials_missing(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    gsync = GoogleSyncClient(cfg)
    assert gsync.is_configured() is False
    res = gsync.push_reminder(
        title="Call Mom",
        trigger_at=datetime(2026, 12, 9, 10, 0, tzinfo=timezone.utc).isoformat(),
        sync_to_google=True,
    )
    assert res.synced is False
    assert res.skipped_reason == "missing_credentials"


def test_firewall_ignores_common_words_in_long_facts_and_blocks_entities(tmp_path: Path) -> None:
    from brain.db import BrainDatabase
    from brain.router import PrivacyFirewall

    db = BrainDatabase(db_path=tmp_path / "dhatri.db")
    try:
        db.upsert_fact(
            key="inbox_notes",
            content="Passport office authentication rules and Python schedule scripts",
            category="inbox",
        )
        db.upsert_fact(key="pet_name", content="Bruno", category="personal")

        firewall = PrivacyFirewall(db)
        general_verdict = firewall.inspect(
            "How does Python office software handle passport authentication?",
            source="text",
        )
        assert general_verdict.blocked is False

        entity_verdict = firewall.inspect(
            "Tell me about Bruno training tips",
            source="text",
        )
        assert entity_verdict.blocked is True
        assert any("Bruno" in reason for reason in entity_verdict.reasons)
    finally:
        db.close()


def test_visual_query_when_vision_offline_returns_offline_without_leaking_facts(
    tmp_path: Path,
) -> None:
    from unittest.mock import patch
    from brain.config import BrainConfig
    from brain.core import DhatriEngine

    cfg = BrainConfig(
        db_path=tmp_path / "dhatri.db",
        inbox_dir=tmp_path / "inbox",
        processed_dir=tmp_path / "inbox" / "processed",
        credentials_path=tmp_path / "missing_creds.json",
        token_path=tmp_path / "missing_token.json",
        auto_start_ollama=False,
        master_guard_enabled=False,
    )
    with patch("brain.core.LocalClerk.ensure_running", return_value=True), patch(
        "brain.core.get_visual_context_for_query",
        return_value=("", "offline"),
    ):
        engine = DhatriEngine(config=cfg, start_background=False)
        try:
            engine.db.upsert_fact(key="office_locker_code", content="4419", category="personal")
            resp = engine.process_input("What do you see right now?", source="text")
            assert resp.route == "VISION_OFFLINE"
            assert resp.source == "local"
            assert "4419" not in resp.spoken_text
            assert "off" in resp.spoken_text.lower()
        finally:
            engine.shutdown()


def test_privacy_firewall_blocks_telugu_tenglish_and_hindi_personal_cues(tmp_path: Path) -> None:
    from brain.db import BrainDatabase
    from brain.router import PrivacyFirewall

    db = BrainDatabase(db_path=tmp_path / "dhatri.db")
    try:
        firewall = PrivacyFirewall(db)
        for prompt in (
            "/ask Repu naa meeting eppudu?",
            "/ask రేపు నా షెడ్యూల్ ఏంటి?",
            "/ask Kal mera meeting kab hai?",
        ):
            verdict = firewall.inspect(prompt, source="text")
            assert verdict.blocked is True, f"Expected firewall block for: {prompt}"

        general = firewall.inspect("/ask What is rizz in gen z slang?", source="text")
        assert general.blocked is False
    finally:
        db.close()


def test_privacy_firewall_unicode_entities_and_no_greedy_na_false_positive(tmp_path: Path) -> None:
    from brain.db import BrainDatabase
    from brain.router import PrivacyFirewall

    db = BrainDatabase(db_path=tmp_path / "dhatri.db")
    try:
        db.upsert_fact("నా పేరు", "హార్దిక్", category="personal")
        db.upsert_fact("keys", "ఇంటి తాళం కప్బోర్డ్‌లో ద్రావణం పక్కన ఉంది", category="personal")
        firewall = PrivacyFirewall(db)

        assert firewall.inspect("/ask హార్దిక్ గురించి చెప్పు", source="text").blocked is True
        assert firewall.inspect("/ask తాళం ఎక్కడ?", source="text").blocked is True
        # Ensure standalone 'నా' no longer false-matches 'నాలుగు' ("four")
        assert firewall.inspect("/ask నాలుగు వేదాలు ఏమిటి?", source="text").blocked is False
    finally:
        db.close()


def test_router_uses_search_keywords_for_bilingual_local_read(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    db = BrainDatabase(cfg.db_path)
    try:
        db.upsert_fact("dentist_appointment", "Dentist checkup on Friday at 4pm", category="personal")
        local_clerk = MagicMock()
        local_clerk.embed.return_value = None
        local_clerk.extract_intent_and_actions.return_value = ClerkExtraction(
            route="LOCAL_MEMORY_READ",
            actions=[],
            search_keywords="dentist appointment",
        )
        local_clerk.answer_local.return_value = "Your dentist checkup is Friday at 4pm."
        cloud_thinker = MagicMock()
        router = SplitBrainRouter(cfg, db, local_clerk, cloud_thinker, GoogleSyncClient(cfg))

        res = router.handle_input("నా దంతవైద్యుడి అపాయింట్‌మెంట్ ఎప్పుడు?")
        assert res.source == "local"
        local_clerk.embed.assert_called_once_with("dentist appointment")
        assert res.metadata["memories_retrieved"] >= 1
    finally:
        db.close()
