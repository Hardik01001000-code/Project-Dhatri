"""Fail-closed Master Identity, Room Presence & Owner Password Override guard.

Uses Python stdlib only (`hashlib.pbkdf2_hmac` + `hmac.compare_digest`).
Reads live Vision state strictly through `get_latest_visual_snapshot()` so
untrusted callers can never spoof `visual_context` to bypass authorization.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from brain.config import BrainConfig
from brain.vision_bridge import get_latest_visual_snapshot

PASSWORD_HASH_SCHEME = "pbkdf2_sha256"
PASSWORD_ITERATIONS = 200_000
MIN_PASSWORD_LENGTH = 4
MAX_FAILED_ATTEMPTS = 5
LOCKOUT_COOLDOWN_SEC = 30.0


def hash_password(raw_password: str, *, iterations: int = PASSWORD_ITERATIONS) -> str:
    """Hash an owner password/passphrase/PIN using salted PBKDF2-HMAC-SHA256."""
    pw = str(raw_password or "")
    if len(pw) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Owner password must be at least {MIN_PASSWORD_LENGTH} characters.")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", pw.encode("utf-8"), salt, int(iterations))
    return f"{PASSWORD_HASH_SCHEME}${int(iterations)}${salt.hex()}${digest.hex()}"


def verify_password(raw_password: str, encoded_hash: str) -> bool:
    """Constant-time verification of a password against a stored PBKDF2 hash."""
    if not raw_password or not encoded_hash:
        return False
    parts = str(encoded_hash).strip().split("$")
    if len(parts) != 4 or parts[0] != PASSWORD_HASH_SCHEME:
        return False
    try:
        iterations = int(parts[1])
        salt = bytes.fromhex(parts[2])
        expected = bytes.fromhex(parts[3])
    except ValueError:
        return False
    if iterations < 10_000 or not salt or not expected:
        return False
    actual = hashlib.pbkdf2_hmac("sha256", str(raw_password).encode("utf-8"), salt, iterations)
    return hmac.compare_digest(actual, expected)


@dataclass(frozen=True)
class PresenceVerdict:
    """Authoritative identity & room-presence decision for a single access check."""

    state: str
    is_master_authorized: bool
    active_label: str
    others_present: bool = False
    present_known_names: list[str] = field(default_factory=list)
    unknown_faces_count: int = 0
    person_count: int = 0
    reasons: list[str] = field(default_factory=list)
    unlock_expires_in_sec: int = 0
    room_override_active: bool = False
    revoked_normal_unlock: bool = False


class _SceneFacts:
    """Internal parsed representation of a single Vision broadcast snapshot."""

    __slots__ = (
        "snap_state",
        "master_seen",
        "master_sim_ok",
        "has_spoof",
        "has_ambiguous",
        "present_known_names",
        "unknown_faces_count",
        "person_count",
        "others_present",
        "reasons",
    )

    def __init__(self, snap_state: str) -> None:
        self.snap_state = snap_state
        self.master_seen = False
        self.master_sim_ok = True
        self.has_spoof = False
        self.has_ambiguous = False
        self.present_known_names: list[str] = []
        self.unknown_faces_count = 0
        self.person_count = 0
        self.others_present = False
        self.reasons: list[str] = []


class MasterGuard:
    """Thread-safe fail-closed access guard backed by Vision presence + owner password."""

    def __init__(
        self,
        config: BrainConfig,
        snapshot_provider: Callable[[], tuple[dict[str, Any] | None, str]] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.config = config
        self._snapshot_provider = snapshot_provider or get_latest_visual_snapshot
        self._normal_unlock_until: float | None = None
        self._room_override_until: float | None = None
        self._one_shot_override = False
        self._failed_attempts = 0
        self._lockout_until = 0.0

    def has_password_configured(self) -> bool:
        with self._lock:
            return bool((self.config.master_password_hash or "").strip())

    def reload_config(self, config: BrainConfig) -> None:
        with self._lock:
            prev_hash = (self.config.master_password_hash or "").strip()
            new_hash = (config.master_password_hash or "").strip()
            self.config = config
            if new_hash != prev_hash or not config.master_guard_enabled:
                self._clear_unlock_slots_locked()

    def lock(self) -> None:
        """Immediately revoke all manual password and room-override authorizations."""
        with self._lock:
            self._clear_unlock_slots_locked()

    def consume_one_shot(self) -> None:
        """Consume a single-request room-override authorization after request completion."""
        with self._lock:
            self._one_shot_override = False

    def lockout_remaining_sec(self, now_monotonic: float | None = None) -> int:
        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        with self._lock:
            rem = self._lockout_until - now
            return max(0, int(round(rem))) if rem > 0.0 else 0

    def unlock_with_password(
        self,
        raw_password: str,
        *,
        allow_others: bool = False,
        one_shot: bool = False,
        now_monotonic: float | None = None,
    ) -> tuple[bool, str]:
        """Verify owner password with brute-force lockout and grant scoped unlock."""
        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        with self._lock:
            encoded = (self.config.master_password_hash or "").strip()
            if not encoded:
                return False, "not_configured"
            if now < self._lockout_until:
                return False, "locked_out"

            if not verify_password(raw_password, encoded):
                self._failed_attempts += 1
                if self._failed_attempts >= MAX_FAILED_ATTEMPTS:
                    self._lockout_until = now + LOCKOUT_COOLDOWN_SEC
                    self._failed_attempts = 0
                    return False, "locked_out"
                return False, "invalid"

            self._failed_attempts = 0
            self._lockout_until = 0.0
            if one_shot:
                self._one_shot_override = True
            elif allow_others:
                ttl = max(30, int(self.config.master_room_override_ttl_seconds))
                self._room_override_until = now + float(ttl)
                self._one_shot_override = False
            else:
                ttl = max(30, int(self.config.master_unlock_ttl_seconds))
                self._normal_unlock_until = now + float(ttl)
                self._one_shot_override = False
            return True, "ok"

    def evaluate(self, now_monotonic: float | None = None) -> PresenceVerdict:
        """Compute current fail-closed authorization verdict from live Vision + unlocks."""
        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        with self._lock:
            master_name = (self.config.master_name or "Master").strip()
            if not self.config.master_guard_enabled:
                return PresenceVerdict(
                    state="guard_disabled",
                    is_master_authorized=True,
                    active_label=f"{master_name} (Guard Off)",
                )

            scene = self._inspect_snapshot()
            self._prune_expired_locked(now)

            if self._one_shot_override:
                return PresenceVerdict(
                    state="master_room_override_once",
                    is_master_authorized=True,
                    active_label=f"{master_name} (One-Shot Override)",
                    others_present=scene.others_present,
                    present_known_names=list(scene.present_known_names),
                    unknown_faces_count=scene.unknown_faces_count,
                    person_count=scene.person_count,
                    reasons=["owner password one-shot override"],
                    unlock_expires_in_sec=0,
                    room_override_active=True,
                )

            if self._room_override_until is not None and now < self._room_override_until:
                rem = max(1, int(round(self._room_override_until - now)))
                return PresenceVerdict(
                    state="master_room_override",
                    is_master_authorized=True,
                    active_label=f"{master_name} (Room Override)",
                    others_present=scene.others_present,
                    present_known_names=list(scene.present_known_names),
                    unknown_faces_count=scene.unknown_faces_count,
                    person_count=scene.person_count,
                    reasons=["owner password room override"],
                    unlock_expires_in_sec=rem,
                    room_override_active=True,
                )

            revoked = False
            if scene.others_present:
                if self._normal_unlock_until is not None:
                    self._normal_unlock_until = None
                    revoked = True
                return self._locked_scene_verdict(scene, revoked=revoked)

            if scene.snap_state == "active" and scene.master_seen and scene.master_sim_ok:
                self._failed_attempts = 0
                self._lockout_until = 0.0
                return PresenceVerdict(
                    state="master_alone",
                    is_master_authorized=True,
                    active_label=f"{master_name} (Master)",
                    others_present=False,
                    person_count=scene.person_count,
                    reasons=["verified master alone on camera"],
                )

            if self._normal_unlock_until is not None and now < self._normal_unlock_until:
                rem = max(1, int(round(self._normal_unlock_until - now)))
                return PresenceVerdict(
                    state="master_password_unlocked",
                    is_master_authorized=True,
                    active_label=f"{master_name} (Password Unlocked)",
                    others_present=False,
                    person_count=scene.person_count,
                    reasons=["owner password session"],
                    unlock_expires_in_sec=rem,
                )

            return self._locked_fallback_verdict(scene)

    def can_announce_reminders(self, now_monotonic: float | None = None) -> bool:
        """Allow spoken/toast due reminders only when authorized outside a one-shot reveal."""
        verdict = self.evaluate(now_monotonic=now_monotonic)
        return verdict.is_master_authorized and verdict.state != "master_room_override_once"

    def get_status_dict(
        self,
        *,
        queued_reminders: int = 0,
        pending_challenge: bool = False,
        now_monotonic: float | None = None,
    ) -> dict[str, Any]:
        """Return safe non-sensitive status payload (never includes password hash)."""
        verdict = self.evaluate(now_monotonic=now_monotonic)
        with self._lock:
            return {
                "guard_enabled": bool(self.config.master_guard_enabled),
                "master_name": self.config.master_name,
                "presence_state": verdict.state,
                "is_master_authorized": verdict.is_master_authorized,
                "active_label": verdict.active_label,
                "others_present": verdict.others_present,
                "present_known_names": verdict.present_known_names,
                "unknown_faces_count": verdict.unknown_faces_count,
                "person_count": verdict.person_count,
                "reasons": verdict.reasons,
                "unlock_expires_in_sec": verdict.unlock_expires_in_sec,
                "room_override_active": verdict.room_override_active,
                "password_configured": bool((self.config.master_password_hash or "").strip()),
                "lockout_remaining_sec": self.lockout_remaining_sec(now_monotonic=now_monotonic),
                "queued_reminders_count": max(0, int(queued_reminders)),
                "pending_password_challenge": bool(pending_challenge),
            }

    def _clear_unlock_slots_locked(self) -> None:
        self._normal_unlock_until = None
        self._room_override_until = None
        self._one_shot_override = False

    def _prune_expired_locked(self, now: float) -> None:
        if self._normal_unlock_until is not None and now >= self._normal_unlock_until:
            self._normal_unlock_until = None
        if self._room_override_until is not None and now >= self._room_override_until:
            self._room_override_until = None

    def _inspect_snapshot(self) -> _SceneFacts:
        try:
            data, state = self._snapshot_provider()
        except Exception:
            data, state = None, "offline"
        scene = _SceneFacts(state)
        if state != "active" or not isinstance(data, dict):
            return scene

        master_label_low = (self.config.master_face_label or self.config.master_name or "").strip().lower()
        min_sim = max(0.0, float(self.config.master_min_face_similarity or 0.0))

        seen_others: set[str] = set()
        face_details = data.get("face_details")
        if isinstance(face_details, list) and face_details:
            for fd in face_details:
                if not isinstance(fd, dict):
                    continue
                if not bool(fd.get("is_live", True)):
                    scene.has_spoof = True
                if bool(fd.get("is_ambiguous", False)):
                    scene.has_ambiguous = True
                if not bool(fd.get("is_known", False)):
                    continue
                name = str(fd.get("name") or "").strip()
                if not name:
                    continue
                if name.lower() == master_label_low:
                    scene.master_seen = True
                    if min_sim > 0.0:
                        sim = fd.get("similarity")
                        if sim is None or float(sim) < min_sim:
                            scene.master_sim_ok = False
                elif name.lower() not in seen_others:
                    seen_others.add(name.lower())
                    scene.present_known_names.append(name)

        rec_faces = data.get("recognized_faces")
        if isinstance(rec_faces, list):
            for raw_name in rec_faces:
                name = str(raw_name or "").strip()
                if not name:
                    continue
                if name.lower() == master_label_low:
                    if not scene.master_seen:
                        scene.master_seen = True
                        if min_sim > 0.0:
                            scene.master_sim_ok = False
                elif name.lower() not in seen_others:
                    seen_others.add(name.lower())
                    scene.present_known_names.append(name)

        scene.unknown_faces_count = max(0, int(data.get("unknown_faces_count", 0) or 0))
        obj_counts = data.get("object_counts")
        if isinstance(obj_counts, dict):
            scene.person_count = max(0, int(obj_counts.get("person", 0) or 0))

        if scene.has_spoof:
            scene.reasons.append("liveness check failed")
        if scene.has_ambiguous:
            scene.reasons.append("ambiguous face match")
        if scene.unknown_faces_count > 0:
            scene.reasons.append(f"{scene.unknown_faces_count} unrecognized face(s)")
        if scene.present_known_names:
            scene.reasons.append(f"guest visible ({', '.join(scene.present_known_names)})")
        if self.config.master_block_multi_person and scene.person_count > 1:
            scene.reasons.append(f"{scene.person_count} people detected")
        if scene.master_seen and not scene.master_sim_ok:
            scene.reasons.append("master face similarity below configured minimum")

        scene.others_present = bool(
            scene.has_spoof
            or scene.has_ambiguous
            or scene.unknown_faces_count > 0
            or scene.present_known_names
            or (self.config.master_block_multi_person and scene.person_count > 1)
        )
        return scene

    def _locked_scene_verdict(self, scene: _SceneFacts, *, revoked: bool) -> PresenceVerdict:
        if scene.has_spoof:
            state, label = "spoof_or_ambiguous", "Locked (Spoof Alert)"
        elif scene.has_ambiguous:
            state, label = "spoof_or_ambiguous", "Locked (Ambiguous Face)"
        elif scene.unknown_faces_count > 0:
            state = "master_with_others" if scene.master_seen else "guest_present"
            label = "Locked (Unrecognized Person)"
        elif scene.present_known_names:
            state = "master_with_others" if scene.master_seen else "guest_present"
            if len(scene.present_known_names) == 1 and not scene.master_seen:
                label = f"Guest: {scene.present_known_names[0]}"
            else:
                label = "Locked (Guest Present)"
        else:
            state, label = "multi_person_detected", "Locked (Multiple People)"

        return PresenceVerdict(
            state=state,
            is_master_authorized=False,
            active_label=label,
            others_present=True,
            present_known_names=list(scene.present_known_names),
            unknown_faces_count=scene.unknown_faces_count,
            person_count=scene.person_count,
            reasons=list(scene.reasons),
            revoked_normal_unlock=revoked,
        )

    @staticmethod
    def _locked_fallback_verdict(scene: _SceneFacts) -> PresenceVerdict:
        if scene.snap_state == "offline":
            return PresenceVerdict(
                state="vision_offline",
                is_master_authorized=False,
                active_label="Locked (Camera Off)",
                reasons=["vision camera is offline"],
            )
        if scene.snap_state == "stale":
            return PresenceVerdict(
                state="vision_stale",
                is_master_authorized=False,
                active_label="Locked (Vision Stale)",
                reasons=["vision status is stale"],
            )
        reasons = list(scene.reasons) if scene.reasons else ["master face not visible"]
        return PresenceVerdict(
            state="no_face_visible",
            is_master_authorized=False,
            active_label="Locked (No Master Visible)",
            person_count=scene.person_count,
            reasons=reasons,
        )
