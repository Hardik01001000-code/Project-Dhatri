"""Split-Brain router, 0 ms manual overrides, Fail-Closed Privacy Firewall, and speak formatter."""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable

from brain.cloud_thinker import CloudThinker
from brain.config import BrainConfig
from brain.db import BrainDatabase, parse_datetime_aware
from brain.google_sync import GoogleSyncClient
from brain.local_clerk import ClerkExtraction, ExtractedAction, LocalClerk, strip_think_tags
from brain.master_guard import MasterGuard, PresenceVerdict

_GUARD_CMD_RE = re.compile(
    r"^\s*/(unlock|password|lock|whoami)(?:\s+(.*))?$",
    re.IGNORECASE | re.DOTALL,
)
_PREFIX_RE = re.compile(r"^\s*/(remind|save|local|ask)(?:\s+(.*))?$", re.IGNORECASE | re.DOTALL)
_WHO_VISIBLE_RE = re.compile(
    r"\b(?:who\s+is\s+(?:here|there|in\s+front|visible)|who\s+do\s+you\s+see)\b",
    re.IGNORECASE,
)
_GUEST_CONFIDENTIAL_RE = re.compile(
    r"\b(?:e-?mails?|gmail|outlook|mail|inbox|passwords?|passcode|pin|otp|"
    r"bank(?:ing)?|cards?|upi|salary|ssn|aadhaar|pan|address(?:es)?|phone|number|"
    r"contacts?|private|secrets?|confidential|diary|journal|files?|documents?|"
    r"pdfs?|receipts?|invoices?|schedules?|calendars?|meetings?|appointments?|"
    r"reminders?|to-?do|notes?|tasks?|master|owner)\b",
    re.IGNORECASE,
)
_CHALLENGE_CANCEL_RE = re.compile(
    r"^\s*(?:cancel|never\s*mind|stop|no|abort|skip)[.!,\s]*$",
    re.IGNORECASE,
)
PASSWORD_CHALLENGE_TTL_SEC = 120.0
_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:https?://|www\.)[^)]+\)")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MD_SYMBOLS_RE = re.compile(r"[`*_~>#]+")
_BULLET_PREFIX_RE = re.compile(r"(?m)^\s*(?:[-*•]+|\d+[.)])\s+")
_JSON_LIKE_RE = re.compile(r"^\s*[\[{].*[\]}]\s*$", re.DOTALL)

_PERSONAL_TRIGGER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("reminder trigger", re.compile(r"\bremind(?:er|ers|ing)?\b", re.IGNORECASE)),
    ("schedule trigger", re.compile(r"\b(?:my\s+)?schedule\b", re.IGNORECASE)),
    ("calendar trigger", re.compile(r"\b(?:my\s+)?calendar\b", re.IGNORECASE)),
    ("temporal personal cue", re.compile(r"\b(?:tomorrow|today|tonight|yesterday)\b", re.IGNORECASE)),
    ("memory trigger", re.compile(r"\bremember\b", re.IGNORECASE)),
    ("personal pronoun", re.compile(r"\b(?:my|mine|myself)\b", re.IGNORECASE)),
    ("self query", re.compile(r"\b(?:am\s+i|do\s+i|did\s+i|have\s+i|who\s+am\s+i)\b", re.IGNORECASE)),
    (
        "local store cue",
        re.compile(
            r"\b(?:my\s+(?:notes?|tasks?|to-?do|appointments?|meetings?)|to-?do\s+list|inbox|dhatri\.db)\b",
            re.IGNORECASE,
        ),
    ),
    ("vision sensor cue", re.compile(r"\b(?:camera|webcam|do\s+you\s+see|what\s+do\s+you\s+see)\b", re.IGNORECASE)),
    (
        "telugu/tenglish personal cue",
        re.compile(
            r"\b(?:repu|eeroju|eroju|ellundi|ninna|ivala|gurthu|gurtu|naa)\b"
            r"|\bna\s+(?:schedule|meeting|reminder|notes?|calendar|peru|name|work)\b"
            r"|(?:^|\s)(?:ఈరోజు|రేపు|ఎల్లుండి|నిన్న|ఇవాళ|నా|నాకు|నన్ను|నాది)(?=$|[\s,.!?;:'\"()])"
            r"|(?:^|\s)(?:గుర్తు|రిమైండర్|షెడ్యూల్|క్యాలెండర్)[\u0C00-\u0C7F]*",
            re.IGNORECASE,
        ),
    ),
    (
        "hindi/hinglish personal cue",
        re.compile(
            r"\b(?:kal|aaj|parso|mera|meri|mere|mujhe)\b|\byaad\s+(?:dila|rakh)\w*\b"
            r"|(?:^|\s)(?:कल|आज|परसों|मेरा|मेरी|मेरे|मुझे)(?=$|[\s,.!?;:'\"()])"
            r"|(?:^|\s)(?:याद\s+दिला|याद\s+रख|रिमाइंडर|शेड्यूल)[\u0900-\u097F]*",
            re.IGNORECASE,
        ),
    ),
)
_GREETING_RE = re.compile(
    r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|thanks?|thank\s+you)"
    r"(?:\s+dhatri)?[!,.\s]*$",
    re.IGNORECASE,
)

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was",
        "were", "have", "has", "had", "you", "your", "about", "into", "not",
        "fact", "note", "notes", "general", "inbox", "date", "code", "name",
        "office", "file", "document", "text", "info", "information",
        "python", "windows", "linux", "software", "hardware", "server",
        "client", "database", "schedule", "authentication", "always",
        "please", "section", "chapter", "summary", "overview",
    }
)


def format_for_speak(text: str) -> str:
    """Normalize text into clean, concise, speakable plain text (no JSON, markdown, or URLs)."""
    cleaned = strip_think_tags(text or "")
    if not cleaned:
        return ""
    if _JSON_LIKE_RE.match(cleaned):
        return "Done."
    cleaned = _CODE_BLOCK_RE.sub(" ", cleaned)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = _BULLET_PREFIX_RE.sub("", cleaned)
    cleaned = _MD_SYMBOLS_RE.sub("", cleaned)
    cleaned = re.sub(r"\s*\n+\s*", " ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


def parse_manual_prefix(raw_text: str) -> tuple[str | None, str]:
    """Detect 0 ms manual routing prefix (`/remind`, `/save`, `/local`, `/ask`)."""
    match = _PREFIX_RE.match(raw_text or "")
    if not match:
        return None, (raw_text or "").strip()
    return match.group(1).lower(), (match.group(2) or "").strip()


def redact_guard_command(raw_text: str) -> str:
    """Mask plaintext passwords in `/unlock <pw>` or `/password <pw>` for UI/logs."""
    match = _GUARD_CMD_RE.match(raw_text or "")
    if not match:
        return raw_text
    cmd = match.group(1).lower()
    body = (match.group(2) or "").strip()
    if cmd in ("unlock", "password") and body:
        return f"/{cmd} ••••••"
    return raw_text


@dataclass(frozen=True)
class FirewallVerdict:
    """Result of deterministic Fail-Closed Privacy Firewall check."""

    blocked: bool
    reasons: list[str] = field(default_factory=list)


@dataclass
class PendingConfirmation:
    """In-memory pending cloud confirmation when PrivacyFirewall blocks a prompt."""

    prompt: str
    reasons: list[str]
    created_monotonic: float


@dataclass
class PendingPasswordChallenge:
    """Short-lived locked request awaiting owner password verification for replay."""

    challenge_id: str
    prompt: str
    source: str
    image_b64: str | None
    visual_context: str | None
    offline_mode: bool
    others_present: bool
    created_monotonic: float


@dataclass
class BrainResponse:
    """Unified Split-Brain response returned alongside clean speakable plain text."""

    spoken_text: str
    route: str
    source: str  # "local" | "cloud" | "firewall" | "system"
    model: str
    actions: list[dict[str, Any]] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    confirmation_required: bool = False
    blocked_reasons: list[str] = field(default_factory=list)
    fallback_used: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


class PrivacyFirewall:
    """Deterministic local Python guard blocking personal prompts from reaching Gemini."""

    def __init__(self, db: BrainDatabase) -> None:
        self.db = db

    def inspect(
        self,
        prompt: str,
        *,
        source: str = "text",
        has_image: bool = False,
        has_visual_context: bool = False,
    ) -> FirewallVerdict:
        reasons: list[str] = []
        if source in ("vision", "inbox"):
            reasons.append(f"personal source ({source})")
        if has_image or has_visual_context:
            reasons.append("visual sensor context")

        text = (prompt or "").strip()
        for label, pattern in _PERSONAL_TRIGGER_PATTERNS:
            if pattern.search(text):
                reasons.append(label)

        for entity in self._collect_fact_tokens():
            if all(ord(ch) < 128 for ch in entity):
                matched = bool(re.search(rf"\b{re.escape(entity)}\b", text, re.IGNORECASE))
            else:
                # Avoid Python \b failure on trailing Indic combining marks (Mn/Mc).
                matched = bool(
                    re.search(
                        rf"(?:^|(?<=[\s,.;:!?'\"()])){re.escape(entity)}(?=$|[\s,.;:!?'\"()])",
                        text,
                        re.IGNORECASE,
                    )
                )
            if matched:
                reasons.append(f"stored fact entity ({entity})")
                break

        return FirewallVerdict(blocked=bool(reasons), reasons=reasons)

    def _collect_fact_tokens(self) -> list[str]:
        tokens: list[str] = []
        seen: set[str] = set()
        for row in self.db.list_facts(limit=200):
            key_phrase = str(row.get("key") or "").replace("_", " ").strip()
            if key_phrase.lower().startswith("inbox "):
                key_phrase = key_phrase[6:].strip()
            is_hashed_key = bool(re.fullmatch(r"fact\s+[0-9a-f]{10}", key_phrase.lower()))
            if not is_hashed_key and len(key_phrase) >= 4 and key_phrase.lower() not in _STOPWORDS:
                self._add_unique_token(tokens, seen, key_phrase)

            content = str(row.get("content") or "").strip()
            words = content.split()
            is_long_prose = len(words) > 4
            if 1 <= len(words) <= 4 and len(content) >= 3:
                if content.lower() not in _STOPWORDS:
                    self._add_unique_token(tokens, seen, content)
            for idx, match in enumerate(
                re.finditer(r"\b(?:[A-Z][A-Za-z0-9_-]{2,}|[A-Za-z0-9_-]*\d+[A-Za-z0-9_-]*)\b", content)
            ):
                tok = match.group(0)
                has_digit = any(ch.isdigit() for ch in tok)
                is_sentence_start = match.start() == 0 or bool(
                    re.search(r"[.!?\n:]\s*$", content[: match.start()])
                )
                if is_long_prose and is_sentence_start and not has_digit:
                    continue
                if idx == 0 and tok.lower() in _STOPWORDS:
                    continue
                if tok.lower() not in _STOPWORDS and len(tok) >= 3:
                    self._add_unique_token(tokens, seen, tok)
            for indic_match in re.finditer(r"[\u0900-\u097F\u0C00-\u0C7F]{3,}", content):
                self._add_unique_token(tokens, seen, indic_match.group(0))
        return tokens

    @staticmethod
    def _add_unique_token(tokens: list[str], seen: set[str], value: str) -> None:
        low = value.lower()
        if low not in seen:
            seen.add(low)
            tokens.append(value)


def _format_conflict_warning(conflicts: list[dict[str, Any]]) -> str:
    if not conflicts:
        return ""
    parts = []
    for item in conflicts[:3]:
        title = item.get("title", "another reminder")
        trig = item.get("trigger_at", "")
        parts.append(f"{title} at {trig}")
    return " Warning: this overlaps with " + ", ".join(parts) + "."


class SplitBrainRouter:
    """Coordinates 0 ms prefixes, MasterGuard, PrivacyFirewall, LocalClerk, CloudThinker & Sync."""

    def __init__(
        self,
        config: BrainConfig,
        db: BrainDatabase,
        local_clerk: LocalClerk,
        cloud_thinker: CloudThinker,
        google_sync: GoogleSyncClient,
        *,
        master_guard: MasterGuard | None = None,
        on_master_authorized: Callable[[], None] | None = None,
    ) -> None:
        self.config = config
        self.db = db
        self.local_clerk = local_clerk
        self.cloud_thinker = cloud_thinker
        self.google_sync = google_sync
        self.firewall = PrivacyFirewall(db)
        self.master_guard = master_guard or MasterGuard(config)
        self._on_master_authorized = on_master_authorized
        self._pending: PendingConfirmation | None = None
        self._password_challenge: PendingPasswordChallenge | None = None
        self._last_authorized = False

    def clear_pending_confirmation(self) -> None:
        self._pending = None

    def clear_pending_password_challenge(self) -> None:
        self._password_challenge = None

    def has_pending_password_challenge(self) -> bool:
        return self._get_active_challenge() is not None

    def _get_active_challenge(self) -> PendingPasswordChallenge | None:
        chal = self._password_challenge
        if chal is None:
            return None
        if (time.monotonic() - chal.created_monotonic) > PASSWORD_CHALLENGE_TTL_SEC:
            self._password_challenge = None
            return None
        return chal

    def _notify_if_timed_authorized(self, verdict: PresenceVerdict) -> None:
        is_timed_auth = (
            verdict.is_master_authorized
            and verdict.state != "master_room_override_once"
        )
        was_auth = self._last_authorized
        self._last_authorized = is_timed_auth
        if is_timed_auth and not was_auth and self._on_master_authorized is not None:
            try:
                self._on_master_authorized()
            except Exception:
                pass

    def _matches_confidential_for_guest(
        self,
        prompt: str,
        *,
        source: str,
        has_image: bool,
        has_visual_context: bool,
    ) -> bool:
        if source == "inbox" or has_image:
            return True
        if _GUEST_CONFIDENTIAL_RE.search(prompt or ""):
            return True
        master_name = (self.config.master_name or "").strip()
        if len(master_name) >= 3 and re.search(
            rf"\b{re.escape(master_name)}\b", prompt or "", re.IGNORECASE
        ):
            return True
        verdict = self.firewall.inspect(
            prompt,
            source=source,
            has_image=has_image,
            has_visual_context=has_visual_context,
        )
        return verdict.blocked

    def _issue_password_challenge(
        self,
        *,
        prompt: str,
        source: str,
        image_b64: str | None,
        visual_context: str | None,
        offline_mode: bool,
        verdict: PresenceVerdict,
    ) -> BrainResponse:
        if not self.master_guard.has_password_configured():
            reason_txt = (
                "someone else appears to be in the room"
                if verdict.others_present
                else "I cannot verify your face right now"
            )
            msg = (
                f"Confidential info is locked because {reason_txt}, and no owner password "
                f"is set yet. Turn on Vision with {self.config.master_name} alone, or set a "
                "password in Settings under Brain Master Identity."
            )
            return BrainResponse(
                spoken_text=format_for_speak(msg),
                route="PASSWORD_NOT_CONFIGURED",
                source="firewall",
                model="master_guard",
                blocked_reasons=["owner_verification_required"],
                metadata={
                    "ephemeral_no_history": True,
                    "presence_state": verdict.state,
                    "others_present": verdict.others_present,
                    "history_scope": "guest",
                },
            )

        chal = PendingPasswordChallenge(
            challenge_id=uuid.uuid4().hex[:12],
            prompt=prompt,
            source=source,
            image_b64=image_b64,
            visual_context=visual_context,
            offline_mode=offline_mode,
            others_present=verdict.others_present,
            created_monotonic=time.monotonic(),
        )
        self._password_challenge = chal

        if source == "listen":
            msg = (
                "Someone else appears to be in the room. Please enter your owner password privately on screen to unlock this request."
                if verdict.others_present
                else "I cannot verify it is you right now. Please enter your owner password privately on screen to unlock this request."
            )
        elif verdict.others_present:
            msg = (
                "Confidential info is locked because someone else appears to be in the room. "
                "Enter your owner password to reveal this."
            )
        else:
            msg = (
                "Confidential info is locked because I cannot verify your face right now. "
                "Enter your owner password to unlock this."
            )
        return BrainResponse(
            spoken_text=format_for_speak(msg),
            route="PASSWORD_REQUIRED",
            source="firewall",
            model="master_guard",
            confirmation_required=True,
            blocked_reasons=["owner_verification_required"],
            metadata={
                "password_challenge": True,
                "challenge_id": chal.challenge_id,
                "others_present": verdict.others_present,
                "presence_state": verdict.state,
                "reason": verdict.active_label,
                "ephemeral_no_history": True,
                "history_scope": "guest",
            },
        )

    def unlock_and_replay(
        self,
        raw_password: str,
        *,
        allow_others: bool | None = None,
        keep_unlocked: bool = False,
        master_history: list[dict[str, str]] | None = None,
        now: datetime | None = None,
    ) -> BrainResponse:
        """Verify owner password, grant scoped unlock, and replay any pending challenge."""
        verdict = self.master_guard.evaluate()
        chal = self._get_active_challenge()
        eff_allow_others = verdict.others_present if allow_others is None else bool(allow_others)
        use_one_shot = bool(chal is not None and eff_allow_others and not keep_unlocked)

        ok, status = self.master_guard.unlock_with_password(
            raw_password,
            allow_others=eff_allow_others,
            one_shot=use_one_shot,
        )
        if not ok:
            if status == "not_configured":
                msg = (
                    "No owner password is configured yet. Set one in Settings under "
                    "Brain Master Identity."
                )
                route = "PASSWORD_NOT_CONFIGURED"
            elif status == "locked_out":
                self._password_challenge = None
                rem = self.master_guard.lockout_remaining_sec()
                msg = f"Too many failed password attempts. Please wait {rem} seconds before trying again."
                route = "PASSWORD_LOCKED_OUT"
            else:
                msg = "Incorrect owner password. Confidential info remains locked."
                route = "PASSWORD_INVALID"
            return BrainResponse(
                spoken_text=format_for_speak(msg),
                route=route,
                source="firewall",
                model="master_guard",
                metadata={
                    "ephemeral_no_history": True,
                    "unlock_status": status,
                    "presence_state": verdict.state,
                    "history_scope": "guest",
                },
            )

        if chal is None:
            new_verdict = self.master_guard.evaluate()
            self._notify_if_timed_authorized(new_verdict)
            if new_verdict.room_override_active:
                ttl = int(self.config.master_room_override_ttl_seconds)
                msg = (
                    f"Unlocked for {self.config.master_name} with room override for "
                    f"{ttl // 60} minutes." if ttl >= 120 else
                    f"Unlocked for {self.config.master_name} with room override for {ttl} seconds."
                )
            else:
                ttl = int(self.config.master_unlock_ttl_seconds)
                msg = (
                    f"Unlocked for {self.config.master_name} for {ttl // 60} minutes."
                    if ttl >= 120
                    else f"Unlocked for {self.config.master_name} for {ttl} seconds."
                )
            return BrainResponse(
                spoken_text=format_for_speak(msg),
                route="MASTER_UNLOCKED",
                source="system",
                model="master_guard",
                metadata={
                    "ephemeral_no_history": True,
                    "presence_state": new_verdict.state,
                    "room_override_active": new_verdict.room_override_active,
                    "history_scope": "master",
                },
            )

        # Pop challenge before replay so it can never be double-executed.
        self._password_challenge = None
        new_verdict = self.master_guard.evaluate()
        if not use_one_shot:
            self._notify_if_timed_authorized(new_verdict)
        try:
            replayed = self._dispatch_authorized(
                chal.prompt,
                source=chal.source,
                image_b64=chal.image_b64,
                visual_context=chal.visual_context,
                history=master_history,
                offline_mode=chal.offline_mode,
                now=now,
                others_present=eff_allow_others or new_verdict.others_present,
            )
        finally:
            if use_one_shot:
                self.master_guard.consume_one_shot()

        meta = dict(replayed.metadata)
        meta["replayed"] = True
        meta["replayed_prompt"] = chal.prompt
        meta["ephemeral_no_history"] = False
        meta["history_scope"] = "master"
        meta["room_override_active"] = eff_allow_others
        meta["one_shot_override"] = use_one_shot
        return BrainResponse(
            spoken_text=replayed.spoken_text,
            route=replayed.route,
            source=replayed.source,
            model=replayed.model,
            actions=replayed.actions,
            conflicts=replayed.conflicts,
            confirmation_required=replayed.confirmation_required,
            blocked_reasons=replayed.blocked_reasons,
            fallback_used=replayed.fallback_used,
            metadata=meta,
        )

    def resolve_confirmation(self, decision: str) -> BrainResponse | None:
        """Resolve an active PrivacyFirewall confirmation prompt if user replies locally/cloud."""
        pending = self._pending
        if pending is None:
            return None
        if (time.monotonic() - pending.created_monotonic) > 300.0:
            self._pending = None
            return None

        low = (decision or "").strip().lower()
        clean = re.sub(r"[.!?,]+$", "", low).strip()
        if clean in {"local", "keep local", "stay local", "no", "cancel"} or re.search(
            r"\b(?:keep\s+local|stay\s+local)\b", low
        ):
            self._pending = None
            if clean == "cancel":
                return BrainResponse(
                    spoken_text="Cancelled. Nothing was sent to Gemini.",
                    route="FIREWALL_CANCELLED",
                    source="firewall",
                    model="none",
                )
            return self._run_local_read(pending.prompt)

        if clean in {"yes", "send", "gemini", "send to gemini", "send anyway", "confirm cloud"} or re.search(
            r"\b(?:send\s+to\s+gemini|send\s+anyway|confirm\s+cloud)\b", low
        ):
            self._pending = None
            return self._execute_cloud(pending.prompt, route="CLOUD_GEMINI_CONFIRMED")

        return None

    def handle_input(
        self,
        raw_text: str,
        *,
        source: str = "text",
        image_b64: str | None = None,
        visual_context: str | None = None,
        history: list[dict[str, str]] | None = None,
        guest_history: list[dict[str, str]] | None = None,
        offline_mode: bool = False,
        now: datetime | None = None,
    ) -> BrainResponse:
        """Route user/sensor input enforcing MasterGuard, Strict Guest Mode & air-gap."""
        text = (raw_text or "").strip()
        if not text and not image_b64:
            return BrainResponse(
                spoken_text="",
                route="EMPTY",
                source="system",
                model="none",
            )

        guard_match = _GUARD_CMD_RE.match(text)
        if guard_match:
            cmd = guard_match.group(1).lower()
            arg = (guard_match.group(2) or "").strip()
            if cmd == "lock":
                self.master_guard.lock()
                self._pending = None
                self._password_challenge = None
                self._last_authorized = False
                return BrainResponse(
                    spoken_text="Locked. Confidential info is protected.",
                    route="MASTER_LOCKED",
                    source="system",
                    model="master_guard",
                    metadata={"ephemeral_no_history": True, "history_scope": "guest"},
                )
            if cmd == "whoami":
                verdict = self.master_guard.evaluate()
                return BrainResponse(
                    spoken_text=format_for_speak(
                        f"Current identity status is {verdict.active_label}."
                    ),
                    route="IDENTITY_STATUS",
                    source="system",
                    model="master_guard",
                    metadata={
                        "ephemeral_no_history": True,
                        "presence_state": verdict.state,
                        "is_master_authorized": verdict.is_master_authorized,
                        "history_scope": "master" if verdict.is_master_authorized else "guest",
                    },
                )
            # /unlock <pw> or /password <pw>
            if not arg:
                verdict = self.master_guard.evaluate()
                return BrainResponse(
                    spoken_text="Please provide your owner password after unlock.",
                    route="PASSWORD_REQUIRED",
                    source="firewall",
                    model="master_guard",
                    confirmation_required=True,
                    metadata={
                        "password_challenge": True,
                        "others_present": verdict.others_present,
                        "presence_state": verdict.state,
                        "ephemeral_no_history": True,
                        "history_scope": "guest",
                    },
                )
            return self.unlock_and_replay(arg, master_history=history, now=now)

        active_chal = self._get_active_challenge()
        if active_chal is not None:
            if _CHALLENGE_CANCEL_RE.match(text):
                self._password_challenge = None
                return BrainResponse(
                    spoken_text="Cancelled. Confidential info remains locked.",
                    route="PASSWORD_CANCELLED",
                    source="firewall",
                    model="master_guard",
                    metadata={"ephemeral_no_history": True, "history_scope": "guest"},
                )
            if source == "text" and not text.startswith("/"):
                return self.unlock_and_replay(text, master_history=history, now=now)

        verdict = self.master_guard.evaluate()
        if not verdict.is_master_authorized:
            self._pending = None
            self._last_authorized = False
            return self._handle_locked_input(
                text,
                verdict=verdict,
                source=source,
                image_b64=image_b64,
                visual_context=visual_context,
                guest_history=guest_history,
                offline_mode=offline_mode,
                now=now,
            )

        self._notify_if_timed_authorized(verdict)
        try:
            resp = self._dispatch_authorized(
                text,
                source=source,
                image_b64=image_b64,
                visual_context=visual_context,
                history=history,
                offline_mode=offline_mode,
                now=now,
                others_present=verdict.others_present,
            )
        finally:
            if verdict.state == "master_room_override_once":
                self.master_guard.consume_one_shot()
        meta = dict(resp.metadata)
        meta.setdefault("history_scope", "master")
        resp.metadata = meta
        return resp

    def _dispatch_authorized(
        self,
        text: str,
        *,
        source: str = "text",
        image_b64: str | None = None,
        visual_context: str | None = None,
        history: list[dict[str, str]] | None = None,
        offline_mode: bool = False,
        now: datetime | None = None,
        others_present: bool = False,
    ) -> BrainResponse:
        confirmed = self.resolve_confirmation(text)
        if confirmed is not None:
            return confirmed
        self._pending = None

        prefix, body = parse_manual_prefix(text)
        if prefix == "remind":
            return self._handle_remind(body or text, raw_text=text, now=now)
        if prefix == "save":
            return self._handle_save(body or text, raw_text=text, now=now)
        if prefix == "local":
            return self._run_local_read(
                body or text,
                image_b64=image_b64,
                visual_context=visual_context,
                history=history,
                others_present=others_present,
                now=now,
            )
        if prefix == "ask":
            return self._handle_cloud_request(
                body,
                raw_text=text,
                source=source,
                has_image=bool(image_b64),
                has_visual_context=bool(visual_context),
                offline_mode=offline_mode,
            )

        if image_b64 or source in ("vision", "inbox"):
            return self._run_local_read(
                text or "Describe what you see.",
                image_b64=image_b64,
                visual_context=visual_context,
                history=history,
                others_present=others_present,
                now=now,
            )

        if _GREETING_RE.match(text):
            return self._handle_greeting(text, history=history, now=now)

        return self._route_via_local_clerk(
            text,
            visual_context=visual_context,
            history=history,
            offline_mode=offline_mode,
            others_present=others_present,
            now=now,
        )

    def _handle_locked_input(
        self,
        text: str,
        *,
        verdict: PresenceVerdict,
        source: str,
        image_b64: str | None,
        visual_context: str | None,
        guest_history: list[dict[str, str]] | None,
        offline_mode: bool,
        now: datetime | None,
    ) -> BrainResponse:
        prefix, body = parse_manual_prefix(text)
        if prefix in ("remind", "save", "local"):
            return self._issue_password_challenge(
                prompt=text,
                source=source,
                image_b64=image_b64,
                visual_context=visual_context,
                offline_mode=offline_mode,
                verdict=verdict,
            )

        if _WHO_VISIBLE_RE.search(text) and not image_b64:
            if verdict.present_known_names:
                names = ", ".join(verdict.present_known_names)
                msg = f"I can see {names} right now."
            elif verdict.unknown_faces_count > 0:
                msg = f"I see {verdict.unknown_faces_count} unrecognized person right now."
            elif verdict.state in ("vision_offline", "vision_stale"):
                msg = "Vision is currently off, so I cannot see who is there."
            else:
                msg = "I do not see any recognized faces right now."
            return BrainResponse(
                spoken_text=format_for_speak(msg),
                route="GUEST_PRESENCE_READ",
                source="local",
                model="master_guard",
                metadata={"history_scope": "guest", "presence_state": verdict.state},
            )

        target_text = body if prefix == "ask" else text
        if self._matches_confidential_for_guest(
            target_text,
            source=source,
            has_image=bool(image_b64),
            has_visual_context=False,
        ):
            return self._issue_password_challenge(
                prompt=text,
                source=source,
                image_b64=image_b64,
                visual_context=visual_context,
                offline_mode=offline_mode,
                verdict=verdict,
            )

        if prefix == "ask":
            if offline_mode:
                return self._run_guest_local(
                    body, verdict=verdict, guest_history=guest_history, now=now
                )
            resp = self._execute_cloud(body, route="CLOUD_GEMINI")
            resp.metadata = {**resp.metadata, "history_scope": "guest"}
            return resp

        if _GREETING_RE.match(text):
            if verdict.present_known_names and len(verdict.present_known_names) == 1:
                msg = (
                    f"Hi {verdict.present_known_names[0]}! I am in guest mode right now. "
                    f"I can help with general questions, while personal info stays locked for {self.config.master_name}."
                )
            else:
                msg = (
                    "Hello! I am in guest mode right now. "
                    f"I can answer general questions, while personal info stays locked for {self.config.master_name}."
                )
            return BrainResponse(
                spoken_text=format_for_speak(msg),
                route="GUEST_GREETING",
                source="local",
                model="master_guard",
                metadata={"history_scope": "guest"},
            )

        try:
            extraction = self.local_clerk.extract_intent_and_actions(text, now=now)
        except Exception:
            if not offline_mode and self.cloud_thinker.is_configured():
                resp = self._execute_cloud(text, route="CLOUD_GEMINI")
                resp.metadata = {**resp.metadata, "history_scope": "guest"}
                return resp
            return self._run_guest_local(
                text, verdict=verdict, guest_history=guest_history, now=now
            )

        if extraction.route in ("LOCAL_REMINDER", "LOCAL_MEMORY_WRITE"):
            return self._issue_password_challenge(
                prompt=text,
                source=source,
                image_b64=image_b64,
                visual_context=visual_context,
                offline_mode=offline_mode,
                verdict=verdict,
            )
        if extraction.route == "CLOUD_GEMINI" and not offline_mode:
            resp = self._execute_cloud(text, route="CLOUD_GEMINI")
            resp.metadata = {**resp.metadata, "history_scope": "guest"}
            return resp
        return self._run_guest_local(
            text, verdict=verdict, guest_history=guest_history, now=now
        )

    def _run_guest_local(
        self,
        prompt: str,
        *,
        verdict: PresenceVerdict,
        guest_history: list[dict[str, str]] | None = None,
        now: datetime | None = None,
    ) -> BrainResponse:
        try:
            answer = self.local_clerk.answer_guest(
                prompt,
                master_name=self.config.master_name,
                guest_names=verdict.present_known_names,
                history=guest_history,
                now=now,
            )
            spoken = format_for_speak(answer)
        except Exception:
            spoken = (
                "I am in guest mode and cannot access personal information without "
                f"{self.config.master_name}'s password."
            )
        return BrainResponse(
            spoken_text=spoken or "I can only help with general questions in guest mode.",
            route="GUEST_LOCAL_CHAT",
            source="local",
            model=self.config.local_model,
            metadata={"history_scope": "guest", "presence_state": verdict.state},
        )

    def _handle_greeting(
        self,
        text: str,
        *,
        history: list[dict[str, str]] | None = None,
        now: datetime | None = None,
    ) -> BrainResponse:
        """Fast-path pure greetings without running embedding or extraction."""
        try:
            reply = self.local_clerk.answer_local(
                text,
                history=history,
                master_name=self.config.master_name,
                now=now,
            )
            spoken = format_for_speak(reply)
        except Exception:
            spoken = "Hello! How can I help you today?"
        return BrainResponse(
            spoken_text=spoken or "Hello! How can I help you today?",
            route="LOCAL_CHAT",
            source="local",
            model=self.config.local_model,
        )

    def _route_via_local_clerk(
        self,
        text: str,
        *,
        visual_context: str | None = None,
        history: list[dict[str, str]] | None = None,
        offline_mode: bool = False,
        others_present: bool = False,
        now: datetime | None = None,
    ) -> BrainResponse:
        try:
            extraction = self.local_clerk.extract_intent_and_actions(
                text, visual_context=visual_context, now=now
            )
        except Exception as exc:
            return self._fallback_when_clerk_unavailable(
                text, exc=exc, offline_mode=offline_mode
            )

        if extraction.route == "LOCAL_REMINDER":
            return self._execute_reminder_actions(extraction, raw_text=text, now=now)
        if extraction.route == "LOCAL_MEMORY_WRITE":
            return self._execute_memory_write_actions(extraction, raw_text=text, now=now)
        if extraction.route == "CLOUD_GEMINI":
            return self._handle_cloud_request(
                text,
                raw_text=text,
                source="text",
                has_image=False,
                has_visual_context=bool(visual_context),
                offline_mode=offline_mode,
            )
        return self._run_local_read(
            text,
            visual_context=visual_context,
            history=history,
            search_keywords=getattr(extraction, "search_keywords", None),
            others_present=others_present,
            now=now,
        )

    def _fallback_when_clerk_unavailable(
        self,
        text: str,
        *,
        exc: Exception,
        offline_mode: bool,
    ) -> BrainResponse:
        verdict = self.firewall.inspect(text, source="text")
        if verdict.blocked or offline_mode or not self.cloud_thinker.is_configured():
            return BrainResponse(
                spoken_text=format_for_speak(
                    f"My local Ollama clerk is currently unavailable ({exc}). "
                    "Please make sure Ollama is running with qwen3.5:2b."
                ),
                route="LOCAL_UNAVAILABLE",
                source="system",
                model=self.config.local_model,
            )
        return self._handle_cloud_request(text, raw_text=text, source="text")

    def _handle_remind(
        self,
        body: str,
        *,
        raw_text: str,
        now: datetime | None = None,
    ) -> BrainResponse:
        ref_now = now or datetime.now().astimezone()
        try:
            extraction = self.local_clerk.extract_intent_and_actions(body, now=ref_now)
        except Exception:
            extraction = ClerkExtraction(route="LOCAL_REMINDER", actions=[])

        if not extraction.actions:
            default_trig = (ref_now + timedelta(hours=1)).isoformat(timespec="seconds")
            extraction = ClerkExtraction(
                route="LOCAL_REMINDER",
                actions=[
                    ExtractedAction(
                        type="reminder",
                        title=body[:80] or "Reminder",
                        content=body,
                        trigger_at=default_trig,
                        sync_to_google="#local" not in raw_text.lower(),
                    )
                ],
            )
        else:
            normalized_actions = [
                act.model_copy(
                    update={
                        "type": "reminder",
                        "trigger_at": act.trigger_at
                        or (ref_now + timedelta(hours=1)).isoformat(timespec="seconds"),
                    }
                )
                for act in extraction.actions
            ]
            extraction = ClerkExtraction(route="LOCAL_REMINDER", actions=normalized_actions)
        return self._execute_reminder_actions(extraction, raw_text=raw_text, now=ref_now)

    def _handle_save(
        self,
        body: str,
        *,
        raw_text: str,
        now: datetime | None = None,
    ) -> BrainResponse:
        try:
            extraction = self.local_clerk.extract_intent_and_actions(body, now=now)
        except Exception:
            extraction = ClerkExtraction(route="LOCAL_MEMORY_WRITE", actions=[])

        if not extraction.actions:
            key_part, _, val_part = body.partition(":")
            title = key_part.strip()[:60] if val_part else body[:40]
            content = val_part.strip() if val_part else body
            extraction = ClerkExtraction(
                route="LOCAL_MEMORY_WRITE",
                actions=[
                    ExtractedAction(
                        type="fact",
                        title=title or "note",
                        content=content or body,
                        sync_to_google=False,
                    )
                ],
            )
        return self._execute_memory_write_actions(extraction, raw_text=raw_text, now=now)

    def _execute_reminder_actions(
        self,
        extraction: ClerkExtraction,
        *,
        raw_text: str,
        now: datetime | None = None,
    ) -> BrainResponse:
        ref_now = now or datetime.now().astimezone()
        saved_actions: list[dict[str, Any]] = []
        all_conflicts: list[dict[str, Any]] = []
        messages: list[str] = []

        for act in extraction.actions:
            if act.type != "reminder":
                self._persist_non_reminder(act, now=ref_now)
                continue
            trig = act.trigger_at or (ref_now + timedelta(hours=1)).isoformat(timespec="seconds")
            allow_sync = bool(act.sync_to_google) and ("#local" not in raw_text.lower())
            rem_id, conflicts = self.db.add_reminder(
                title=act.title or act.content[:60],
                notes=act.content,
                trigger_at=trig,
                end_time=act.end_time,
                sync_to_google=allow_sync,
                default_duration_minutes=self.config.default_reminder_duration_minutes,
            )
            all_conflicts.extend(conflicts)

            sync_res = self.google_sync.push_reminder(
                title=act.title or act.content[:60],
                notes=act.content,
                trigger_at=trig,
                end_time=act.end_time,
                sync_to_google=allow_sync,
                raw_input=raw_text,
            )
            if sync_res.synced and sync_res.external_id:
                self.db.update_reminder_google_id(rem_id, sync_res.external_id)

            item_meta = {
                "id": rem_id,
                "type": "reminder",
                "title": act.title,
                "trigger_at": trig,
                "end_time": act.end_time,
                "google_synced": sync_res.synced,
                "google_target": sync_res.target,
                "google_event_id": sync_res.external_id,
            }
            saved_actions.append(item_meta)
            readable_time = parse_datetime_aware(trig).strftime("%A, %b %d at %I:%M %p")
            msg = f"Saved reminder {act.title} for {readable_time}."
            if sync_res.synced and sync_res.target:
                msg += f" Synced to Google {sync_res.target.capitalize()}."
            msg += _format_conflict_warning(conflicts)
            messages.append(msg)

        spoken = format_for_speak(" ".join(messages) or "Reminder saved.")
        return BrainResponse(
            spoken_text=spoken,
            route="LOCAL_REMINDER",
            source="local",
            model=self.config.local_model,
            actions=saved_actions,
            conflicts=all_conflicts,
        )

    def _persist_non_reminder(
        self,
        act: ExtractedAction,
        *,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        ref_now = now or datetime.now().astimezone()
        text_for_embed = f"{act.title}: {act.content}".strip(": ")
        embedding = self.local_clerk.embed(text_for_embed)

        if act.type == "ephemeral" or (act.type == "note" and act.expires_at):
            exp = act.expires_at or (
                ref_now + timedelta(hours=self.config.default_ephemeral_ttl_hours)
            ).isoformat(timespec="seconds")
            row_id = self.db.add_ephemeral(act.content, expires_at=exp, embedding=embedding)
            return {"id": row_id, "type": "ephemeral", "expires_at": exp, "content": act.content}

        cat = "note" if act.type == "note" else "fact"
        row_id = self.db.upsert_fact(
            key=act.title or act.content[:40],
            content=act.content,
            category=cat,
            embedding=embedding,
        )
        return {"id": row_id, "type": cat, "key": act.title, "content": act.content}

    def _execute_memory_write_actions(
        self,
        extraction: ClerkExtraction,
        *,
        raw_text: str,
        now: datetime | None = None,
    ) -> BrainResponse:
        saved: list[dict[str, Any]] = []
        for act in extraction.actions:
            if act.type == "reminder":
                return self._execute_reminder_actions(extraction, raw_text=raw_text, now=now)
            saved.append(self._persist_non_reminder(act, now=now))
        summary = (
            f"Saved {saved[0]['type']} locally."
            if saved
            else "Saved to local memory."
        )
        return BrainResponse(
            spoken_text=format_for_speak(summary),
            route="LOCAL_MEMORY_WRITE",
            source="local",
            model=self.config.local_model,
            actions=saved,
        )

    def _run_local_read(
        self,
        prompt: str,
        *,
        image_b64: str | None = None,
        visual_context: str | None = None,
        history: list[dict[str, str]] | None = None,
        search_keywords: str | None = None,
        others_present: bool = False,
        now: datetime | None = None,
    ) -> BrainResponse:
        clean_kw = (search_keywords or "").strip()
        embed_input = clean_kw or prompt
        fts_input = f"{prompt} {clean_kw}".strip() if clean_kw else prompt
        query_emb = self.local_clerk.embed(embed_input)
        memories = self.db.search_memories(fts_input, query_embedding=query_emb, top_k=5)
        reminders = self.db.list_reminders(status="pending", limit=10)
        try:
            answer = self.local_clerk.answer_local(
                prompt,
                memories=memories,
                reminders=reminders,
                visual_context=visual_context,
                image_b64=image_b64,
                history=history,
                master_name=self.config.master_name,
                others_present=others_present,
                now=now,
            )
            spoken = format_for_speak(answer)
        except Exception as exc:
            if memories:
                spoken = format_for_speak(
                    f"From local memory: {memories[0].get('content', '')}"
                )
            elif reminders:
                spoken = format_for_speak(
                    f"Upcoming reminder: {reminders[0].get('title', '')} at {reminders[0].get('trigger_at', '')}"
                )
            else:
                spoken = format_for_speak(
                    f"I could not reach Ollama locally ({exc})."
                )

        return BrainResponse(
            spoken_text=spoken or "I checked your local memory and found nothing matching that.",
            route="LOCAL_MEMORY_READ",
            source="local",
            model=self.config.local_model,
            metadata={"memories_retrieved": len(memories), "reminders_checked": len(reminders)},
        )

    def _handle_cloud_request(
        self,
        prompt: str,
        *,
        raw_text: str,
        source: str = "text",
        has_image: bool = False,
        has_visual_context: bool = False,
        offline_mode: bool = False,
    ) -> BrainResponse:
        _ = raw_text
        if offline_mode:
            return self._run_local_read(prompt)

        verdict = self.firewall.inspect(
            prompt,
            source=source,
            has_image=has_image,
            has_visual_context=has_visual_context,
        )
        if verdict.blocked:
            self._pending = PendingConfirmation(
                prompt=prompt,
                reasons=verdict.reasons,
                created_monotonic=time.monotonic(),
            )
            reasons_txt = ", ".join(verdict.reasons)
            msg = (
                f"Privacy check paused this cloud request because it matched {reasons_txt}. "
                "Would you like me to keep it local or send it to Gemini anyway? "
                "Reply keep local or send to Gemini."
            )
            return BrainResponse(
                spoken_text=format_for_speak(msg),
                route="FIREWALL_BLOCKED",
                source="firewall",
                model="privacy_firewall",
                confirmation_required=True,
                blocked_reasons=verdict.reasons,
            )

        return self._execute_cloud(prompt, route="CLOUD_GEMINI")

    def _execute_cloud(self, prompt: str, *, route: str) -> BrainResponse:
        if not self.cloud_thinker.is_configured():
            return BrainResponse(
                spoken_text="Gemini API key is not configured. Add GEMINI_API_KEY to your dot env file or use local mode.",
                route="CLOUD_UNCONFIGURED",
                source="system",
                model=self.config.cloud_primary_model,
            )
        try:
            res = self.cloud_thinker.ask(prompt)
            return BrainResponse(
                spoken_text=format_for_speak(res.text),
                route=route,
                source="cloud",
                model=res.model,
                fallback_used=res.fallback_used,
            )
        except Exception as exc:
            return BrainResponse(
                spoken_text=format_for_speak(f"Cloud thinker could not complete the request: {exc}"),
                route="CLOUD_ERROR",
                source="cloud",
                model=self.config.cloud_primary_model,
            )
