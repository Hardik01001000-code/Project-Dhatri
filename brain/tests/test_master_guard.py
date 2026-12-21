"""Tests for MasterGuard, Owner Password challenge/replay, room override, and API gating."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from brain.cloud_thinker import CloudResult
from brain.config import BrainConfig
from brain.core import DhatriEngine
from brain.db import BrainDatabase
from brain.google_sync import GoogleSyncClient
from brain.local_clerk import ClerkExtraction
from brain.main import create_app
from brain.master_guard import (
    LOCKOUT_COOLDOWN_SEC,
    MAX_FAILED_ATTEMPTS,
    MasterGuard,
    hash_password,
    verify_password,
)
from brain.router import redact_guard_command
from brain.scheduler import BrainScheduler


def _make_config(tmp_path: Path, *, password_hash: str = "", **overrides: Any) -> BrainConfig:
    inbox = tmp_path / "Dhatri_Inbox"
    base = dict(
        project_root=tmp_path,
        brain_dir=tmp_path / "brain",
        db_path=tmp_path / "brain" / "dhatri.db",
        inbox_dir=inbox,
        processed_dir=inbox / "processed",
        credentials_path=tmp_path / "missing_creds.json",
        token_path=tmp_path / "missing_token.json",
        gemini_api_key="dummy-key",
        enable_toast_notifications=False,
        master_guard_enabled=True,
        master_name="Hardik",
        master_face_label="Hardik",
        master_password_hash=password_hash,
        master_unlock_ttl_seconds=300,
        master_room_override_ttl_seconds=120,
        master_block_multi_person=True,
    )
    base.update(overrides)
    return BrainConfig(**base)


def _active_snap(
    *,
    recognized: list[str] | None = None,
    face_details: list[dict[str, Any]] | None = None,
    unknown_count: int = 0,
    person_count: int = 1,
) -> tuple[dict[str, Any], str]:
    rec = recognized if recognized is not None else []
    details = face_details
    if details is None:
        details = [
            {
                "name": name,
                "is_known": True,
                "is_live": True,
                "is_ambiguous": False,
                "similarity": 0.72,
            }
            for name in rec
        ]
    return (
        {
            "status": "running",
            "timestamp": 1.0,
            "recognized_faces": rec,
            "face_details": details,
            "unknown_faces_count": unknown_count,
            "object_counts": {"person": person_count},
        },
        "active",
    )


def _make_engine(
    tmp_path: Path,
    snapshot_box: dict[str, tuple[dict[str, Any] | None, str]],
    *,
    password: str | None = "HardikSecret!23",
    **cfg_overrides: Any,
) -> tuple[DhatriEngine, MagicMock, MagicMock]:
    pw_hash = hash_password(password) if password is not None else ""
    cfg = _make_config(tmp_path, password_hash=pw_hash, **cfg_overrides)
    db = BrainDatabase(cfg.db_path)
    db.upsert_fact("email", "hardik@example.com", category="personal")
    db.upsert_fact("dog_name", "Bruno", category="personal")

    local_clerk = MagicMock()
    local_clerk.embed.return_value = None
    local_clerk.is_available.return_value = True
    local_clerk.list_models.return_value = ["qwen3.5:2b"]
    local_clerk.extract_intent_and_actions.return_value = ClerkExtraction(
        route="LOCAL_MEMORY_READ", actions=[]
    )
    local_clerk.answer_local.return_value = "Your email is hardik@example.com."
    local_clerk.answer_guest.return_value = "Water boils at 100 degrees Celsius."

    cloud_thinker = MagicMock()
    cloud_thinker.is_configured.return_value = True
    cloud_thinker.ask.return_value = CloudResult(
        text="Photosynthesis converts light into energy.",
        model="gemini-4-hydrogen",
    )

    guard = MasterGuard(cfg, snapshot_provider=lambda: snapshot_box["val"])
    engine = DhatriEngine(
        config=cfg,
        db=db,
        local_clerk=local_clerk,
        cloud_thinker=cloud_thinker,
        google_sync=GoogleSyncClient(cfg),
        master_guard=guard,
        start_background=False,
    )
    return engine, local_clerk, cloud_thinker


def test_password_hashing_rate_limit_and_ttl(tmp_path: Path) -> None:
    encoded = hash_password("MyPass!42")
    assert encoded.startswith("pbkdf2_sha256$")
    assert "MyPass!42" not in encoded
    assert verify_password("MyPass!42", encoded) is True
    assert verify_password("Wrong!42", encoded) is False
    assert verify_password("MyPass!42", "") is False

    try:
        hash_password("123")
        assert False, "Expected ValueError for short password"
    except ValueError:
        pass

    cfg_empty = _make_config(tmp_path, password_hash="")
    guard_empty = MasterGuard(cfg_empty, snapshot_provider=lambda: (None, "offline"))
    assert guard_empty.unlock_with_password("MyPass!42") == (False, "not_configured")

    cfg = _make_config(tmp_path, password_hash=encoded, master_unlock_ttl_seconds=60)
    guard = MasterGuard(cfg, snapshot_provider=lambda: (None, "offline"))

    t0 = 100.0
    for i in range(MAX_FAILED_ATTEMPTS - 1):
        assert guard.unlock_with_password("bad", now_monotonic=t0 + i) == (False, "invalid")
    assert guard.unlock_with_password("bad", now_monotonic=t0 + 4) == (False, "locked_out")
    assert guard.unlock_with_password("MyPass!42", now_monotonic=t0 + 10) == (False, "locked_out")

    after_cooldown = t0 + 4 + LOCKOUT_COOLDOWN_SEC + 1
    assert guard.unlock_with_password("MyPass!42", now_monotonic=after_cooldown) == (True, "ok")
    assert guard.evaluate(now_monotonic=after_cooldown + 5).state == "master_password_unlocked"
    assert guard.evaluate(now_monotonic=after_cooldown + 65).state == "vision_offline"


def test_presence_matrix_and_camera_off_unlock_revokes_on_intruder(tmp_path: Path) -> None:
    snap: dict[str, tuple[dict[str, Any] | None, str]] = {"val": (None, "offline")}
    cfg = _make_config(tmp_path, password_hash=hash_password("Secret99"))
    guard = MasterGuard(cfg, snapshot_provider=lambda: snap["val"])

    assert guard.evaluate().state == "vision_offline"
    snap["val"] = (None, "stale")
    assert guard.evaluate().state == "vision_stale"
    snap["val"] = _active_snap(recognized=[], person_count=0)
    assert guard.evaluate().state == "no_face_visible"

    # Guest alone
    snap["val"] = _active_snap(recognized=["Gopala"], person_count=1)
    v_guest = guard.evaluate()
    assert v_guest.state == "guest_present"
    assert v_guest.active_label == "Guest: Gopala"
    assert v_guest.is_master_authorized is False
    assert v_guest.others_present is True

    # Master + Siddu
    snap["val"] = _active_snap(recognized=["Hardik", "Siddu"], person_count=2)
    assert guard.evaluate().state == "master_with_others"
    assert guard.evaluate().is_master_authorized is False

    # Master + unknown face
    snap["val"] = _active_snap(recognized=["Hardik"], unknown_count=1, person_count=2)
    assert guard.evaluate().state == "master_with_others"
    assert guard.evaluate().is_master_authorized is False

    # Shoulder-surfer (YOLO person count > 1 even with only Hardik's face visible)
    snap["val"] = _active_snap(recognized=["Hardik"], unknown_count=0, person_count=2)
    v_multi = guard.evaluate()
    assert v_multi.state == "multi_person_detected"
    assert v_multi.is_master_authorized is False
    assert v_multi.others_present is True

    # Spoofed face
    snap["val"] = _active_snap(
        recognized=["Hardik"],
        face_details=[{"name": "Hardik", "is_known": True, "is_live": False, "is_ambiguous": False}],
        person_count=1,
    )
    assert guard.evaluate().state == "spoof_or_ambiguous"
    assert guard.evaluate().is_master_authorized is False

    # Ambiguous face
    snap["val"] = _active_snap(
        recognized=["Hardik"],
        face_details=[{"name": "Hardik", "is_known": True, "is_live": True, "is_ambiguous": True}],
        person_count=1,
    )
    assert guard.evaluate().state == "spoof_or_ambiguous"
    assert guard.evaluate().is_master_authorized is False

    # Master alone -> authorized
    snap["val"] = _active_snap(recognized=["Hardik"], person_count=1)
    v_master = guard.evaluate()
    assert v_master.state == "master_alone"
    assert v_master.is_master_authorized is True

    # Camera-off password session auto-revokes immediately when Gopala enters frame
    snap["val"] = (None, "offline")
    assert guard.unlock_with_password("Secret99", allow_others=False, now_monotonic=10.0) == (True, "ok")
    assert guard.evaluate(now_monotonic=15.0).is_master_authorized is True
    snap["val"] = _active_snap(recognized=["Gopala"], person_count=1)
    v_revoked = guard.evaluate(now_monotonic=20.0)
    assert v_revoked.is_master_authorized is False
    assert v_revoked.revoked_normal_unlock is True
    # Stays revoked even after Gopala leaves and camera goes offline again
    snap["val"] = (None, "offline")
    assert guard.evaluate(now_monotonic=25.0).is_master_authorized is False


def test_password_challenge_replay_and_room_override_and_zero_leak(tmp_path: Path) -> None:
    snap: dict[str, tuple[dict[str, Any] | None, str]] = {"val": (None, "offline")}
    engine, local_clerk, cloud_thinker = _make_engine(tmp_path, snap)
    try:
        # Master fact seeded in DB and shields Hardik from cloud
        assert engine.db.get_fact_by_key("master_name")["content"] == "Hardik"

        # 1. Camera off -> confidential question triggers PASSWORD_REQUIRED
        res_chal = engine.process_input("What is my email?", source="text")
        assert res_chal.route == "PASSWORD_REQUIRED"
        assert res_chal.confirmation_required is True
        assert "hardik@example.com" not in res_chal.spoken_text
        assert "bruno" not in res_chal.spoken_text.lower()
        local_clerk.answer_local.assert_not_called()

        # Wrong password keeps challenge alive
        bad_res = engine.unlock_and_replay("WrongPass")
        assert bad_res.route == "PASSWORD_INVALID"
        assert engine.has_pending_password_challenge() is True

        # Valid password unlocks timed camera-off session AND replays immediately
        ok_res = engine.unlock_and_replay("HardikSecret!23")
        assert ok_res.metadata.get("replayed") is True
        assert "hardik@example.com" in ok_res.spoken_text
        assert local_clerk.answer_local.call_args.kwargs["master_name"] == "Hardik"

        # Password never stored in either conversation window
        master_hist = str(engine.memory.get_conversation_window(scope="master"))
        guest_hist = str(engine.memory.get_conversation_window(scope="guest"))
        assert "HardikSecret!23" not in master_hist
        assert "HardikSecret!23" not in guest_hist
        assert "What is my email?" in master_hist
        assert redact_guard_command("/unlock HardikSecret!23") == "/unlock ••••••"
        assert redact_guard_command("/password HardikSecret!23") == "/password ••••••"

        # 2. Gopala enters -> camera-off session revoked; confidential query asks password again
        snap["val"] = _active_snap(recognized=["Hardik", "Gopala"], person_count=2)
        res_guest_chal = engine.process_input("What is my email?", source="listen")
        assert res_guest_chal.route == "PASSWORD_REQUIRED"
        assert "privately on screen" in res_guest_chal.spoken_text.lower()
        assert res_guest_chal.metadata["others_present"] is True

        # Voice chatter while challenge is active MUST NOT consume password guesses
        chatter = engine.process_input("hey pass me the water", source="listen")
        assert chatter.route != "PASSWORD_INVALID"
        assert engine.has_pending_password_challenge() is True

        # One-shot room override (keep_unlocked=False) reveals once and immediately re-locks!
        reveal_once = engine.unlock_and_replay(
            "HardikSecret!23", allow_others=True, keep_unlocked=False
        )
        assert reveal_once.metadata.get("replayed") is True
        assert reveal_once.metadata.get("one_shot_override") is True
        assert "hardik@example.com" in reveal_once.spoken_text
        assert engine.master_guard.evaluate().is_master_authorized is False

        # Very next confidential request asks for password again
        next_chal = engine.process_input("Tell me about Bruno", source="text")
        assert next_chal.route == "PASSWORD_REQUIRED"
        assert "bruno" not in next_chal.spoken_text.lower()

        # Timed room override (keep_unlocked=True) stays unlocked for follow-ups even with Gopala present
        reveal_keep = engine.unlock_and_replay(
            "HardikSecret!23", allow_others=True, keep_unlocked=True
        )
        assert reveal_keep.metadata.get("room_override_active") is True
        assert engine.master_guard.evaluate().state == "master_room_override"
        follow_up = engine.process_input("What is my email?", source="text")
        assert follow_up.route != "PASSWORD_REQUIRED"

        # /lock immediately locks everything
        lock_res = engine.process_input("/lock", source="text")
        assert lock_res.route == "MASTER_LOCKED"
        assert engine.master_guard.evaluate().is_master_authorized is False

        # 3. Strict Guest Mode: greetings, clean /ask, and isolated guest history
        greet = engine.process_input("Hello", source="text")
        assert greet.route == "GUEST_GREETING"
        assert "Gopala" in greet.spoken_text

        clean_ask = engine.process_input("/ask How does photosynthesis work?", source="text")
        assert clean_ask.source == "cloud"
        cloud_thinker.ask.assert_called_once_with("How does photosynthesis work?")

        # General local guest chat must NOT receive Master conversation history
        local_clerk.extract_intent_and_actions.return_value = ClerkExtraction(
            route="LOCAL_MEMORY_READ", actions=[]
        )
        local_clerk.answer_guest.return_value = "Water boils at 100 Celsius."
        guest_q = engine.process_input("At what temperature does water boil?", source="text")
        assert guest_q.route == "GUEST_LOCAL_CHAT"
        passed_hist = str(local_clerk.answer_guest.call_args.kwargs.get("history") or [])
        assert "hardik@example.com" not in passed_hist
    finally:
        engine.shutdown()


def test_password_not_configured_and_cancel_and_firewall_reset(tmp_path: Path) -> None:
    snap: dict[str, tuple[dict[str, Any] | None, str]] = {"val": (None, "offline")}
    engine_no_pw, _, _ = _make_engine(tmp_path, snap, password=None)
    try:
        res = engine_no_pw.process_input("What is my email?", source="text")
        assert res.route == "PASSWORD_NOT_CONFIGURED"
        assert "settings" in res.spoken_text.lower()
    finally:
        engine_no_pw.shutdown()

    # Pending firewall confirmation cleared when guest enters so guest can't say "send to gemini"
    snap["val"] = _active_snap(recognized=["Hardik"], person_count=1)
    engine, _, cloud_thinker = _make_engine(tmp_path, snap)
    try:
        fw = engine.process_input("/ask Tell me about Bruno", source="text")
        assert fw.route == "FIREWALL_BLOCKED"
        snap["val"] = _active_snap(recognized=["Gopala"], person_count=1)
        guest_try = engine.process_input("send to gemini", source="text")
        assert guest_try.route != "CLOUD_GEMINI_CONFIRMED"
        cloud_thinker.ask.assert_not_called()

        # Cancel clears pending password challenge
        c1 = engine.process_input("What is my email?", source="text")
        assert c1.route == "PASSWORD_REQUIRED"
        c2 = engine.process_input("cancel", source="text")
        assert c2.route == "PASSWORD_CANCELLED"
        assert engine.has_pending_password_challenge() is False
    finally:
        engine.shutdown()


def test_scheduler_holds_due_reminders_silently_until_master_authorized(tmp_path: Path) -> None:
    cfg = _make_config(
        tmp_path,
        password_hash=hash_password("Pw1234"),
        enable_toast_notifications=True,
    )
    db = BrainDatabase(cfg.db_path)
    try:
        due = datetime.now().astimezone() - timedelta(minutes=2)
        db.add_reminder(title="Secret Dentist", trigger_at=due, notes="Room 4B")

        snap: dict[str, tuple[dict[str, Any] | None, str]] = {
            "val": _active_snap(recognized=["Gopala"], person_count=1)
        }
        guard = MasterGuard(cfg, snapshot_provider=lambda: snap["val"])
        toasts: list[tuple[str, str]] = []
        spoken: list[str] = []
        sched = BrainScheduler(
            cfg,
            db,
            speak_callback=spoken.append,
            toast_sender=lambda t, m: toasts.append((t, m)) or True,
            can_announce_callback=guard.can_announce_reminders,
        )

        # Held silently while guest is present
        assert sched.poll_once() == []
        assert sched.get_deferred_count() == 1
        assert toasts == []
        assert spoken == []
        assert len(db.list_reminders(status="pending")) == 1

        # One-shot room override still suppresses background reminders
        assert guard.unlock_with_password("Pw1234", allow_others=True, one_shot=True) == (True, "ok")
        assert sched.flush_if_authorized() == []
        assert toasts == []
        guard.consume_one_shot()

        # Once Hardik is verified alone, queued reminder announces immediately
        snap["val"] = _active_snap(recognized=["Hardik"], person_count=1)
        fired = sched.flush_if_authorized()
        assert len(fired) == 1
        assert sched.get_deferred_count() == 0
        assert len(toasts) == 1
        assert "Secret Dentist" in spoken[0]
    finally:
        db.close()


def test_fastapi_endpoints_gated_and_ignore_spoofed_visual_context(tmp_path: Path) -> None:
    snap: dict[str, tuple[dict[str, Any] | None, str]] = {"val": (None, "offline")}
    engine, _, _ = _make_engine(tmp_path, snap)
    try:
        client = TestClient(create_app(engine))

        # Locked reads return 403
        assert client.get("/facts").status_code == 403
        assert client.get("/reminders").status_code == 403
        assert client.post("/inbox/scan").status_code == 403

        # /identity never leaks password hash
        id_resp = client.get("/identity")
        assert id_resp.status_code == 200
        id_json = id_resp.json()
        assert id_json["is_master_authorized"] is False
        assert "master_password_hash" not in str(id_json)
        assert "pbkdf2_sha256" not in str(id_json)

        # Caller-supplied visual_context MUST NOT bypass MasterGuard!
        spoof_resp = client.post(
            "/process",
            json={
                "text": "What is my email?",
                "visual_context": {"recognized_faces": ["Hardik"]},
            },
        )
        assert spoof_resp.status_code == 200
        assert spoof_resp.json()["route"] == "PASSWORD_REQUIRED"

        # Wrong password -> 401
        bad = client.post("/unlock", json={"password": "wrong"})
        assert bad.status_code == 401
        assert bad.json()["unlocked"] is False

        # Correct password -> 200 + replays pending challenge!
        good = client.post("/unlock", json={"password": "HardikSecret!23"})
        assert good.status_code == 200
        assert good.json()["unlocked"] is True
        assert good.json()["response"]["metadata"]["replayed"] is True
        assert "hardik@example.com" in good.json()["response"]["spoken_text"]

        # Reads now return 200
        assert client.get("/facts").status_code == 200
        assert client.get("/reminders").status_code == 200

        # Lock -> 403 again
        assert client.post("/lock").status_code == 200
        assert client.get("/facts").status_code == 403
    finally:
        engine.shutdown()
