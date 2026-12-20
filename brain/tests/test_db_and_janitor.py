"""Tests for SQLite FTS5 + sqlite-vec, expiry enforcement, janitor, dates, and conflicts."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from brain.config import BrainConfig
from brain.db import BrainDatabase
from brain.local_clerk import ExtractedAction, validate_action_dates
from brain.scheduler import BrainScheduler


def _make_config(tmp_path: Path) -> BrainConfig:
    inbox = tmp_path / "Dhatri_Inbox"
    return BrainConfig(
        project_root=tmp_path,
        brain_dir=tmp_path / "brain",
        db_path=tmp_path / "brain" / "dhatri.db",
        inbox_dir=inbox,
        processed_dir=inbox / "processed",
        credentials_path=tmp_path / "credentials.json",
        token_path=tmp_path / "token.json",
        gemini_api_key="",
        enable_toast_notifications=False,
    )


def test_facts_upsert_overwrites_without_duplicates(tmp_path: Path) -> None:
    db = BrainDatabase(tmp_path / "dhatri.db")
    try:
        emb1 = [0.1] * 768
        emb2 = [0.2] * 768
        id1 = db.upsert_fact("Favorite Coffee", "Oat latte", category="preference", embedding=emb1)
        id2 = db.upsert_fact("favorite_coffee", "Black americano", category="preference", embedding=emb2)

        assert id1 == id2
        facts = db.list_facts()
        assert len(facts) == 1
        assert facts[0]["key"] == "favorite_coffee"
        assert facts[0]["content"] == "Black americano"

        hits = db.search_memories("americano", query_embedding=emb2, top_k=5)
        assert any(h["content"] == "Black americano" for h in hits)
        assert not any(h["content"] == "Oat latte" for h in hits)
    finally:
        db.close()


def test_expired_ephemeral_excluded_from_search_and_purged_by_janitor(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    db = BrainDatabase(cfg.db_path)
    try:
        past = datetime.now(timezone.utc) - timedelta(hours=2)
        future = datetime.now(timezone.utc) + timedelta(hours=4)

        expired_vec = [0.9] + [0.0] * 767
        active_vec = [0.8] + [0.0] * 767

        db.add_ephemeral("Expired flight gate B12", expires_at=past, embedding=expired_vec)
        db.add_ephemeral("Active dentist receipt in drawer", expires_at=future, embedding=active_vec)

        # Zero-Hallucination check across FTS5 + sqlite-vec search and listing
        fts_and_vec_hits = db.search_memories(
            "flight gate dentist",
            query_embedding=expired_vec,
            top_k=10,
        )
        contents = [h["content"] for h in fts_and_vec_hits]
        assert "Expired flight gate B12" not in contents
        assert "Active dentist receipt in drawer" in contents

        active_rows = db.list_active_ephemeral()
        assert len(active_rows) == 1
        assert active_rows[0]["content"] == "Active dentist receipt in drawer"

        # Janitor permanently deletes expired rows
        scheduler = BrainScheduler(cfg, db)
        purged = scheduler.run_janitor()
        assert purged == 1

        raw_count = db._conn.execute("SELECT COUNT(*) FROM ephemeral").fetchone()[0]
        assert raw_count == 1
    finally:
        db.close()


def test_schedule_conflict_detection_saves_both_and_warns(tmp_path: Path) -> None:
    db = BrainDatabase(tmp_path / "dhatri.db")
    try:
        tz = datetime.now().astimezone().tzinfo
        start1 = datetime(2026, 12, 10, 15, 0, tzinfo=tz)
        end1 = datetime(2026, 12, 10, 16, 0, tzinfo=tz)
        rem1_id, conflicts1 = db.add_reminder(
            title="Design Review",
            trigger_at=start1,
            end_time=end1,
        )
        assert rem1_id > 0
        assert conflicts1 == []

        # Overlapping reminder 15:30 - 16:30
        start2 = datetime(2026, 12, 10, 15, 30, tzinfo=tz)
        end2 = datetime(2026, 12, 10, 16, 30, tzinfo=tz)
        rem2_id, conflicts2 = db.add_reminder(
            title="Dentist Checkup",
            trigger_at=start2,
            end_time=end2,
        )
        assert rem2_id > rem1_id
        assert len(conflicts2) == 1
        assert conflicts2[0]["title"] == "Design Review"

        # Both reminders are saved per user decision
        all_pending = db.list_reminders(status="pending")
        assert [r["title"] for r in all_pending] == ["Design Review", "Dentist Checkup"]

        # Non-overlapping slot later has zero conflicts
        start3 = datetime(2026, 12, 10, 17, 0, tzinfo=tz)
        end3 = datetime(2026, 12, 10, 17, 30, tzinfo=tz)
        _, conflicts3 = db.add_reminder(title="Gym", trigger_at=start3, end_time=end3)
        assert conflicts3 == []
    finally:
        db.close()


def test_validate_action_dates_normalizes_and_fixes_inverted_end(tmp_path: Path) -> None:
    _ = tmp_path
    ref = datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc)
    bad_action = ExtractedAction(
        type="reminder",
        title="Standup",
        content="Daily sync",
        trigger_at="2026-12-06T09:00:00",
        end_time="2026-12-06T08:00:00",
        expires_at="not-a-date",
        sync_to_google=True,
    )
    fixed = validate_action_dates(bad_action, reference_now=ref, default_duration_minutes=30)
    assert fixed.trigger_at is not None
    assert fixed.end_time is not None
    assert datetime.fromisoformat(fixed.end_time) > datetime.fromisoformat(fixed.trigger_at)
    assert fixed.expires_at is None


def test_validate_action_dates_anchors_explicit_times_from_user_text() -> None:
    from datetime import timedelta, timezone
    from brain.local_clerk import ExtractedAction, validate_action_dates

    ist = timezone(timedelta(hours=5, minutes=30))
    ref_now = datetime(2026, 12, 5, 10, 0, tzinfo=ist)

    action_today = ExtractedAction(
        type="reminder",
        title="Drink water",
        content="Drink water",
        trigger_at="2026-12-05T19:00:00",
    )
    fixed_today = validate_action_dates(
        action_today,
        reference_now=ref_now,
        user_text="Remind me to drink water at 4pm",
    )
    parsed_today = datetime.fromisoformat(fixed_today.trigger_at or "")
    assert (parsed_today.year, parsed_today.month, parsed_today.day) == (2026, 12, 5)
    assert (parsed_today.hour, parsed_today.minute) == (16, 0)

    action_tomorrow = ExtractedAction(
        type="reminder",
        title="Call mom",
        content="Call mom",
        trigger_at="2026-12-05T08:00:00",
    )
    fixed_tomorrow = validate_action_dates(
        action_tomorrow,
        reference_now=ref_now,
        user_text="Remind me to call mom tomorrow at 3pm",
    )
    parsed_tomorrow = datetime.fromisoformat(fixed_tomorrow.trigger_at or "")
    assert (parsed_tomorrow.year, parsed_tomorrow.month, parsed_tomorrow.day) == (2026, 12, 6)
    assert (parsed_tomorrow.hour, parsed_tomorrow.minute) == (15, 0)

    action_rel = ExtractedAction(
        type="reminder",
        title="Check oven",
        content="Check oven",
        trigger_at="2026-12-05T18:00:00",
    )
    fixed_rel = validate_action_dates(
        action_rel,
        reference_now=ref_now,
        user_text="Remind me to check oven in 20 minutes",
    )
    parsed_rel = datetime.fromisoformat(fixed_rel.trigger_at or "")
    assert (parsed_rel.year, parsed_rel.month, parsed_rel.day) == (2026, 12, 5)
    assert (parsed_rel.hour, parsed_rel.minute) == (10, 20)

    fixed_tenglish = validate_action_dates(
        ExtractedAction(
            type="reminder",
            title="Team sync",
            content="Team sync",
            trigger_at="2026-12-05T08:00:00",
        ),
        reference_now=ref_now,
        user_text="Repu 4pm ki team sync pettu bro",
    )
    parsed_tenglish = datetime.fromisoformat(fixed_tenglish.trigger_at or "")
    assert (parsed_tenglish.year, parsed_tenglish.month, parsed_tenglish.day) == (2026, 12, 6)
    assert (parsed_tenglish.hour, parsed_tenglish.minute) == (16, 0)

    fixed_telugu = validate_action_dates(
        ExtractedAction(
            type="reminder",
            title="Tea break",
            content="Tea break",
            trigger_at="2026-12-05T08:00:00",
        ),
        reference_now=ref_now,
        user_text="ఈరోజు 6pm కి reminder pettu",
    )
    parsed_telugu = datetime.fromisoformat(fixed_telugu.trigger_at or "")
    assert (parsed_telugu.year, parsed_telugu.month, parsed_telugu.day) == (2026, 12, 5)
    assert (parsed_telugu.hour, parsed_telugu.minute) == (18, 0)

    fixed_te_clock = validate_action_dates(
        ExtractedAction(
            type="reminder",
            title="Meeting",
            content="Meeting",
            trigger_at="2026-12-05T08:00:00",
        ),
        reference_now=ref_now,
        user_text="Repu 5 gantalaku sayantram meeting pettu",
    )
    parsed_te_clock = datetime.fromisoformat(fixed_te_clock.trigger_at or "")
    assert (parsed_te_clock.year, parsed_te_clock.month, parsed_te_clock.day) == (2026, 12, 6)
    assert (parsed_te_clock.hour, parsed_te_clock.minute) == (17, 0)

    fixed_hi_clock = validate_action_dates(
        ExtractedAction(
            type="reminder",
            title="Gym",
            content="Gym",
            trigger_at="2026-12-05T19:00:00",
        ),
        reference_now=ref_now,
        user_text="Aaj subah 7 baje gym",
    )
    parsed_hi_clock = datetime.fromisoformat(fixed_hi_clock.trigger_at or "")
    assert (parsed_hi_clock.year, parsed_hi_clock.month, parsed_hi_clock.day) == (2026, 12, 5)
    assert (parsed_hi_clock.hour, parsed_hi_clock.minute) == (7, 0)


def test_telugu_unicode_fts5_and_distinct_non_ascii_fact_keys(tmp_path: Path) -> None:
    db = BrainDatabase(tmp_path / "dhatri.db")
    try:
        id1 = db.upsert_fact("నా పేరు", "హార్దిక్", category="personal")
        id2 = db.upsert_fact("నా ఫోన్", "పిక్సెల్ 9", category="personal")
        assert id1 != id2

        facts = db.list_facts()
        assert len(facts) == 2

        hits = db.search_memories("హార్దిక్", top_k=5)
        assert any(h["content"] == "హార్దిక్" for h in hits)
    finally:
        db.close()
