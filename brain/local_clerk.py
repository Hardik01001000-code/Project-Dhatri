"""Local Clerk: 100% offline Ollama reasoning, multimodal extraction, and embeddings."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from datetime import date, datetime, time as dt_time, timedelta
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field

from brain.config import BrainConfig

RouteType = Literal[
    "LOCAL_REMINDER",
    "LOCAL_MEMORY_WRITE",
    "LOCAL_MEMORY_READ",
    "CLOUD_GEMINI",
]
ActionType = Literal["reminder", "fact", "ephemeral", "note"]

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_REL_OFFSET_RE = re.compile(
    r"\bin\s+(?:(\d+)\s*(minutes?|mins?|m|hours?|hrs?|h|days?|d)|half\s+an\s+hour)\b",
    re.IGNORECASE,
)
_AMPM_TIME_RE = re.compile(
    r"\b(1[0-2]|0?[1-9])(?::([0-5]\d))?\s*(a\.?m\.?|p\.?m\.?)\b",
    re.IGNORECASE,
)
_H24_TIME_RE = re.compile(r"(?:at|@)\s*([01]?\d|2[0-3]):([0-5]\d)\b", re.IGNORECASE)
_INDIC_HOUR_RE = re.compile(
    r"(?:^|(?<=[\s,]))(1[0-2]|0?[1-9])(?::([0-5]\d))?\s*(?:gantalaku|gantalu|baje|గంటలకు|గంటల|बजे)(?=$|[\s,.!?;:])",
    re.IGNORECASE,
)
_INDIC_PM_RE = re.compile(
    r"\b(?:sayantram|saayantram|madhyahnam|ratram|raatri|shaam|raat|dopahar|evening|night|afternoon)\b"
    r"|(?:^|\s)(?:సాయంత్రం|రాత్రి|మధ్యాహ్నం|शाम|रात|दोपहर)(?=$|[\s,.!?;:])",
    re.IGNORECASE,
)
_INDIC_AM_RE = re.compile(
    r"\b(?:udayam|subah|morning)\b|(?:^|\s)(?:ఉదయం|सुबह)(?=$|[\s,.!?;:])",
    re.IGNORECASE,
)
_ISO_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_WEEKDAY_MAP = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}
_WEEKDAY_RE = re.compile(
    r"\b(?:(next)\s+)?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    re.IGNORECASE,
)


class ExtractedAction(BaseModel):
    """Single structured action extracted by the Local Clerk."""

    type: ActionType
    title: str
    content: str
    trigger_at: str | None = None
    end_time: str | None = None
    expires_at: str | None = None
    sync_to_google: bool = True


class ClerkExtraction(BaseModel):
    """Structured routing & extraction output from Local Clerk (temperature=0)."""

    route: RouteType
    actions: list[ExtractedAction] = Field(default_factory=list)
    search_keywords: str | None = None


def strip_think_tags(text: str) -> str:
    """Remove any <think>...</think> reasoning tags emitted by Qwen models."""
    return _THINK_BLOCK_RE.sub("", text or "").strip()


def build_local_time_context(now: datetime | None = None) -> str:
    """Build current local date, day of week, and time block for prompt grounding."""
    local_now = now or datetime.now().astimezone()
    if local_now.tzinfo is None:
        local_now = local_now.replace(tzinfo=datetime.now().astimezone().tzinfo)
    offset = local_now.strftime("%z")
    tz_label = f"{offset[:3]}:{offset[3:]}" if len(offset) == 5 else "local"
    return (
        f"Current local datetime: {local_now.strftime('%A, %Y-%m-%d %H:%M:%S')} "
        f"(UTC{tz_label}). ISO now: {local_now.isoformat(timespec='seconds')}."
    )


def validate_and_normalize_datetime(
    raw_value: str | None,
    *,
    reference_now: datetime | None = None,
) -> str | None:
    """Validate an ISO-8601 datetime string in Python and attach local tz if naive."""
    if not raw_value:
        return None
    cleaned = str(raw_value).strip()
    if cleaned.lower() in ("null", "none", "n/a", ""):
        return None
    try:
        parsed = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
    except ValueError:
        return None

    ref = reference_now or datetime.now().astimezone()
    if parsed.tzinfo is None:
        local_tz = ref.tzinfo or datetime.now().astimezone().tzinfo
        parsed = parsed.replace(tzinfo=local_tz)
    return parsed.isoformat(timespec="seconds")


def _extract_explicit_clock_time(text: str) -> dt_time | None:
    """Extract an explicit clock time (e.g. '4pm', '3:30 pm', 'at 16:00', 'noon') from text."""
    m_ampm = _AMPM_TIME_RE.search(text or "")
    if m_ampm:
        hour = int(m_ampm.group(1))
        minute = int(m_ampm.group(2) or 0)
        meridiem = m_ampm.group(3).replace(".", "").lower()
        if meridiem == "pm" and hour != 12:
            hour += 12
        elif meridiem == "am" and hour == 12:
            hour = 0
        return dt_time(hour=hour, minute=minute, second=0)

    m_24 = _H24_TIME_RE.search(text or "")
    if m_24:
        return dt_time(hour=int(m_24.group(1)), minute=int(m_24.group(2)), second=0)

    low = (text or "").lower()
    m_indic = _INDIC_HOUR_RE.search(text or "")
    if m_indic:
        hour = int(m_indic.group(1))
        minute = int(m_indic.group(2) or 0)
        if _INDIC_PM_RE.search(text or ""):
            if hour != 12:
                hour += 12
            return dt_time(hour=hour, minute=minute, second=0)
        if _INDIC_AM_RE.search(text or ""):
            if hour == 12:
                hour = 0
            return dt_time(hour=hour, minute=minute, second=0)

    if re.search(r"\bnoon\b", low):
        return dt_time(12, 0, 0)
    if re.search(r"\bmidnight\b", low):
        return dt_time(0, 0, 0)
    return None


def _extract_explicit_date(text: str, ref_date: date) -> date | None:
    """Extract an explicit or relative calendar date from natural user text."""
    low = (text or "").lower()
    m_iso = _ISO_DATE_RE.search(text or "")
    if m_iso:
        try:
            return date.fromisoformat(m_iso.group(1))
        except ValueError:
            pass
    if re.search(r"\bday\s+after\s+tomorrow\b|\bellundi\b|\bparso\b|(?:^|\s)(?:ఎల్లుండి|परसों)(?=$|[\s,.!?;:])", low):
        return ref_date + timedelta(days=2)
    if re.search(r"\btomorrow\b|\brepu\b|\bkal\b|(?:^|\s)(?:రేపు|कल)(?=$|[\s,.!?;:])", low):
        return ref_date + timedelta(days=1)
    if re.search(
        r"\b(?:today|tonight|this\s+evening|this\s+afternoon|this\s+morning|eeroju|eroju|ivala|aaj)\b"
        r"|(?:^|\s)(?:ఈరోజు|ఇవాళ|आज)(?=$|[\s,.!?;:])",
        low,
    ):
        return ref_date
    m_wd = _WEEKDAY_RE.search(low)
    if m_wd:
        target_wd = _WEEKDAY_MAP[m_wd.group(2).lower()]
        days_ahead = (target_wd - ref_date.weekday()) % 7
        if days_ahead == 0 or m_wd.group(1):
            days_ahead = days_ahead or 7
        return ref_date + timedelta(days=days_ahead)
    return None


def resolve_datetime_from_text(
    user_text: str,
    extracted_iso: str | None,
    *,
    reference_now: datetime | None = None,
) -> str | None:
    """Anchor LLM-extracted reminder timestamps deterministically against user text."""
    ref = reference_now or datetime.now().astimezone()
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=datetime.now().astimezone().tzinfo)

    text = (user_text or "").strip()
    m_rel = _REL_OFFSET_RE.search(text)
    if m_rel:
        if m_rel.group(1) is None:
            return (ref + timedelta(minutes=30)).isoformat(timespec="seconds")
        amount = int(m_rel.group(1))
        unit = m_rel.group(2).lower()
        if unit.startswith("m"):
            return (ref + timedelta(minutes=amount)).isoformat(timespec="seconds")
        if unit.startswith("h"):
            return (ref + timedelta(hours=amount)).isoformat(timespec="seconds")
        return (ref + timedelta(days=amount)).isoformat(timespec="seconds")

    parsed_date = _extract_explicit_date(text, ref.date())
    parsed_time = _extract_explicit_clock_time(text)

    if parsed_date is not None and parsed_time is not None:
        return datetime.combine(parsed_date, parsed_time, tzinfo=ref.tzinfo).isoformat(timespec="seconds")

    if parsed_time is not None:
        candidate = datetime.combine(ref.date(), parsed_time, tzinfo=ref.tzinfo)
        if candidate <= (ref - timedelta(minutes=5)):
            candidate += timedelta(days=1)
        return candidate.isoformat(timespec="seconds")

    if parsed_date is not None:
        base_time = dt_time(9, 0, 0)
        if extracted_iso:
            try:
                base_time = datetime.fromisoformat(extracted_iso).timetz().replace(tzinfo=None)
            except ValueError:
                pass
        return datetime.combine(parsed_date, base_time, tzinfo=ref.tzinfo).isoformat(timespec="seconds")

    return extracted_iso


def validate_action_dates(
    action: ExtractedAction,
    *,
    reference_now: datetime | None = None,
    default_duration_minutes: int = 30,
    default_ephemeral_ttl_hours: int = 24,
    user_text: str | None = None,
) -> ExtractedAction:
    """Validate and normalize all dates on an ExtractedAction in Python."""
    ref = reference_now or datetime.now().astimezone()
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=datetime.now().astimezone().tzinfo)

    trig = validate_and_normalize_datetime(action.trigger_at, reference_now=ref)
    end = validate_and_normalize_datetime(action.end_time, reference_now=ref)
    exp = validate_and_normalize_datetime(action.expires_at, reference_now=ref)

    orig_duration: timedelta | None = None
    if trig and end:
        orig_dt = datetime.fromisoformat(trig)
        orig_end_dt = datetime.fromisoformat(end)
        if orig_end_dt > orig_dt:
            orig_duration = orig_end_dt - orig_dt

    if action.type == "reminder" and user_text:
        anchored = resolve_datetime_from_text(user_text, trig, reference_now=ref)
        if anchored and anchored != trig:
            trig = anchored
            if orig_duration is not None:
                end = (datetime.fromisoformat(trig) + orig_duration).isoformat(timespec="seconds")

    if trig and end:
        trig_dt = datetime.fromisoformat(trig)
        end_dt = datetime.fromisoformat(end)
        if end_dt <= trig_dt:
            end = (trig_dt + timedelta(minutes=default_duration_minutes)).isoformat(
                timespec="seconds"
            )
    elif trig is None:
        end = None

    if action.type == "ephemeral" and exp is None:
        exp = (ref + timedelta(hours=default_ephemeral_ttl_hours)).isoformat(
            timespec="seconds"
        )

    return action.model_copy(
        update={"trigger_at": trig, "end_time": end, "expires_at": exp}
    )


def _format_memories_block(memories: list[dict[str, Any]] | None) -> str:
    if not memories:
        return "None."
    lines: list[str] = []
    for item in memories:
        src = item.get("source", "memory")
        key = item.get("key")
        content = str(item.get("content", "")).strip()
        exp = item.get("expires_at")
        prefix = f"[{src}:{key}]" if key else f"[{src}]"
        suffix = f" (expires {exp})" if exp else ""
        lines.append(f"- {prefix} {content}{suffix}")
    return "\n".join(lines)


def _format_reminders_block(reminders: list[dict[str, Any]] | None) -> str:
    if not reminders:
        return "None."
    lines: list[str] = []
    for rem in reminders:
        title = str(rem.get("title", "")).strip()
        trig = rem.get("trigger_at", "")
        end = rem.get("end_time")
        status = rem.get("status", "pending")
        span = f"{trig} to {end}" if end else str(trig)
        lines.append(f"- [{status}] {title} @ {span}")
    return "\n".join(lines)


def is_local_ollama_url(url: str) -> bool:
    """Return True if the Ollama URL targets the local machine."""
    try:
        host = (urlparse(url).hostname or "").strip().lower()
    except Exception:
        return False
    return host in ("127.0.0.1", "localhost", "::1", "0.0.0.0")


def resolve_ollama_executable(configured_path: str = "") -> str | None:
    """Locate the Ollama CLI binary without requiring it in the current shell PATH."""
    if configured_path:
        cand = Path(configured_path).expanduser()
        if cand.is_file():
            return str(cand)

    found = shutil.which("ollama")
    if found:
        return found

    if os.name == "nt":
        candidates = (
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe",
            Path(os.environ.get("ProgramFiles", "")) / "Ollama" / "ollama.exe",
        )
        for cand in candidates:
            if cand.is_file():
                return str(cand)
    return None


class LocalClerk:
    """100% offline Ollama client (`qwen3.5:2b` + `nomic-embed-text`)."""

    def __init__(self, config: BrainConfig) -> None:
        self.config = config
        self.base_url = config.ollama_base_url.rstrip("/")
        self.local_model = config.local_model
        self.embed_model = config.embed_model
        self._lock = threading.Lock()
        self._proc_lock = threading.Lock()
        self._managed_process: subprocess.Popen[Any] | None = None
        self._client = httpx.Client(
            timeout=httpx.Timeout(
                connect=5.0,
                read=config.ollama_timeout_sec,
                write=15.0,
                pool=5.0,
            )
        )
        self._avail_cache: tuple[float, bool] | None = None
        self.last_error: str | None = None

    def is_managed_running(self) -> bool:
        with self._proc_lock:
            return self._managed_process is not None and self._managed_process.poll() is None

    def ensure_running(self, timeout_sec: float | None = None) -> bool:
        """Silently launch `ollama serve` if local Ollama is not running yet."""
        if self.is_available(force_refresh=True):
            return True
        if not self.config.auto_start_ollama or not is_local_ollama_url(self.base_url):
            return False

        wait_budget = max(
            1.0,
            float(
                timeout_sec
                if timeout_sec is not None
                else self.config.ollama_startup_timeout_sec
            ),
        )
        with self._proc_lock:
            if self.is_available(force_refresh=True):
                return True
            if self._managed_process is None or self._managed_process.poll() is not None:
                exe = resolve_ollama_executable(self.config.ollama_binary)
                if not exe:
                    self.last_error = "Ollama executable not found."
                    return False
                env = self._build_serve_env()
                flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
                try:
                    self._managed_process = subprocess.Popen(
                        [exe, "serve"],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        env=env,
                        creationflags=flags,
                    )
                except Exception as exc:
                    self.last_error = f"Failed to start Ollama serve: {exc}"
                    self._managed_process = None
                    return False

            deadline = time.monotonic() + wait_budget
            while time.monotonic() < deadline:
                if self.is_available(force_refresh=True):
                    return True
                if self._managed_process.poll() is not None:
                    self._managed_process = None
                    return self.is_available(force_refresh=True)
                time.sleep(0.25)
            return self.is_available(force_refresh=True)

    def _build_serve_env(self) -> dict[str, str]:
        env = os.environ.copy()
        parsed = urlparse(self.base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 11434
        env.setdefault("OLLAMA_HOST", f"{host}:{port}")
        return env

    def stop_managed_server(self) -> None:
        """Terminate only an Ollama server process spawned by this LocalClerk instance."""
        with self._proc_lock:
            proc = self._managed_process
            self._managed_process = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=4.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
        except Exception:
            pass

    def close(self) -> None:
        with self._lock:
            self._client.close()
        self.stop_managed_server()

    def reset_availability(self) -> None:
        self._avail_cache = None

    def is_available(self, force_refresh: bool = False) -> bool:
        now = time.monotonic()
        if not force_refresh and self._avail_cache is not None:
            ts, cached = self._avail_cache
            if (now - ts) < 5.0:
                return cached
        try:
            resp = self._client.get(f"{self.base_url}/api/tags", timeout=2.0)
            ok = resp.status_code == 200
            self.last_error = None if ok else f"HTTP {resp.status_code}"
        except Exception as exc:
            ok = False
            self.last_error = str(exc)
        self._avail_cache = (now, ok)
        return ok

    def list_models(self, force_refresh: bool = False) -> list[str]:
        _ = force_refresh
        try:
            resp = self._client.get(f"{self.base_url}/api/tags", timeout=3.0)
            if resp.status_code != 200:
                return []
            data = resp.json()
            return [
                str(m["name"])
                for m in data.get("models", [])
                if isinstance(m, dict) and m.get("name")
            ]
        except Exception as exc:
            self.last_error = str(exc)
            return []

    def get_running_models(self) -> list[dict[str, Any]]:
        try:
            resp = self._client.get(f"{self.base_url}/api/ps", timeout=2.5)
            if resp.status_code != 200:
                return []
            return list(resp.json().get("models", []) or [])
        except Exception:
            return []

    def _post_with_autostart(self, path: str, payload: dict[str, Any]) -> httpx.Response:
        url = f"{self.base_url}{path}"
        try:
            return self._client.post(url, json=payload)
        except httpx.ConnectError:
            if self.config.auto_start_ollama and self.ensure_running():
                return self._client.post(url, json=payload)
            raise

    def embed(self, text: str) -> list[float] | None:
        """Compute an embedding via local Ollama `nomic-embed-text` on CPU (0 MB VRAM)."""
        cleaned = (text or "").strip()
        if not cleaned:
            return None
        payload = {
            "model": self.embed_model,
            "input": cleaned,
            "keep_alive": "30s",
            "options": {"num_gpu": 0},
        }
        try:
            resp = self._post_with_autostart("/api/embed", payload)
            if resp.status_code == 404:
                legacy = self._post_with_autostart(
                    "/api/embeddings",
                    {
                        "model": self.embed_model,
                        "prompt": cleaned,
                        "options": {"num_gpu": 0},
                    },
                )
                legacy.raise_for_status()
                vec = legacy.json().get("embedding")
                return [float(x) for x in vec] if vec else None
            resp.raise_for_status()
            embeddings = resp.json().get("embeddings") or []
            if embeddings and isinstance(embeddings[0], list):
                return [float(x) for x in embeddings[0]]
            return None
        except Exception as exc:
            self.last_error = str(exc)
            return None

    def _stream_chat_once(self, payload: dict[str, Any]) -> str:
        stream_payload = {**payload, "stream": True}
        chunks: list[str] = []
        with self._client.stream("POST", f"{self.base_url}/api/chat", json=stream_payload) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                msg = data.get("message") or {}
                if msg.get("content"):
                    chunks.append(str(msg["content"]))
        return strip_think_tags("".join(chunks))

    def _chat(
        self,
        messages: list[dict[str, Any]],
        *,
        response_schema: dict[str, Any] | None = None,
        temperature: float | None = None,
        num_predict: int = 384,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.local_model,
            "messages": messages,
            "stream": False,
            "think": False,
            "keep_alive": self.config.keep_alive,
            "options": {
                "temperature": (
                    self.config.local_temperature
                    if temperature is None
                    else float(temperature)
                ),
                "num_ctx": self.config.num_ctx,
                "num_predict": int(num_predict),
            },
        }
        if response_schema is not None:
            payload["format"] = response_schema

        if isinstance(self._client, httpx.Client):
            try:
                return self._stream_chat_once(payload)
            except httpx.ConnectError:
                if self.config.auto_start_ollama and self.ensure_running():
                    return self._stream_chat_once(payload)
                raise

        resp = self._post_with_autostart("/api/chat", payload)
        resp.raise_for_status()
        data = resp.json()
        raw_content = str((data.get("message") or {}).get("content") or "")
        return strip_think_tags(raw_content)

    def extract_intent_and_actions(
        self,
        user_text: str,
        *,
        image_b64: str | None = None,
        visual_context: str | None = None,
        now: datetime | None = None,
    ) -> ClerkExtraction:
        """Classify intent and extract Pydantic-validated actions at temperature=0."""
        ref_now = now or datetime.now().astimezone()
        if ref_now.tzinfo is None:
            ref_now = ref_now.replace(tzinfo=datetime.now().astimezone().tzinfo)
        time_ctx = build_local_time_context(ref_now)
        today_str = ref_now.strftime("%Y-%m-%d (%A)")
        tomorrow_str = (ref_now + timedelta(days=1)).strftime("%Y-%m-%d (%A)")
        sys_prompt = (
            "You are Project Dhatri's offline Local Clerk.\n"
            f"{time_ctx}\n"
            f"Today is {today_str}. Tomorrow is {tomorrow_str}.\n"
            "Classify the user input into one route:\n"
            "- LOCAL_REMINDER: creating or updating a reminder, alarm, meeting, or scheduled event.\n"
            "- LOCAL_MEMORY_WRITE: storing a personal fact, preference, note, or short-lived ephemeral context.\n"
            "- LOCAL_MEMORY_READ: asking about stored facts, schedule, reminders, "
            "notes, camera/vision scene, or local files.\n"
            "- CLOUD_GEMINI: strictly general, non-personal factual/coding/conceptual questions.\n"
            "Extract actions with 24-hour ISO-8601 datetimes using the exact local offset shown above "
            "(example: 3pm=15:00:00, 4pm=16:00:00). "
            "Use type='fact' for permanent personal facts, type='ephemeral' with expires_at for temporary date-bound context, "
            "type='reminder' with trigger_at for alerts/events, and type='note' for general notes. "
            "Set sync_to_google=false if '#local' appears anywhere in the input. "
            "User input may be in English, Telugu, Tenglish, Hindi, Hinglish, or Gen-Z/internet slang; "
            "understand the meaning natively and always write concise English `title` strings. "
            "Examples: 'Repu 5pm ki dentist gurthu cheyyi' -> LOCAL_REMINDER; "
            "'Yo lock in a reminder at 6pm no cap' -> LOCAL_REMINDER; "
            "'Kal mera meeting kab hai?' -> LOCAL_MEMORY_READ with search_keywords='meeting'. "
            "For LOCAL_MEMORY_READ queries in Telugu, Hindi, or slang, set search_keywords to concise English lookup words."
        )

        prompt_parts = []
        if visual_context:
            prompt_parts.append(visual_context)
        prompt_parts.append(user_text or "")
        user_msg: dict[str, Any] = {
            "role": "user",
            "content": "\n\n".join(p for p in prompt_parts if p).strip() or "Analyze image.",
        }
        if image_b64:
            user_msg["images"] = [image_b64]

        raw_json = self._chat(
            [
                {"role": "system", "content": sys_prompt},
                user_msg,
            ],
            response_schema=ClerkExtraction.model_json_schema(),
            temperature=0.0,
        )
        extraction = ClerkExtraction.model_validate_json(raw_json)
        validated = [
            validate_action_dates(
                act,
                reference_now=ref_now,
                default_duration_minutes=self.config.default_reminder_duration_minutes,
                default_ephemeral_ttl_hours=self.config.default_ephemeral_ttl_hours,
                user_text=user_text,
            )
            for act in extraction.actions
        ]
        return ClerkExtraction(
            route=extraction.route,
            actions=validated,
            search_keywords=extraction.search_keywords,
        )

    def answer_local(
        self,
        prompt: str,
        *,
        memories: list[dict[str, Any]] | None = None,
        reminders: list[dict[str, Any]] | None = None,
        visual_context: str | None = None,
        image_b64: str | None = None,
        history: list[dict[str, str]] | None = None,
        master_name: str | None = None,
        others_present: bool = False,
        now: datetime | None = None,
    ) -> str:
        """Synthesize a concise, speakable local answer grounded strictly in local state."""
        time_ctx = build_local_time_context(now)
        mem_block = _format_memories_block(memories)
        rem_block = _format_reminders_block(reminders)

        owner_line = ""
        if master_name:
            if others_present:
                owner_line = (
                    f"Owner / Master: {master_name}. You are answering a request verified "
                    "by the owner's password while others may be present; answer only what was asked.\n"
                )
            else:
                owner_line = (
                    f"Owner / Master: {master_name}. You are speaking privately with {master_name}.\n"
                )

        sys_prompt = (
            "You are Dhatri, a helpful, concise local AI assistant.\n"
            f"{owner_line}"
            f"{time_ctx}\n"
            "Answer using ONLY the verified local context below. If the context does not contain "
            "an answer, say so honestly without inventing dates or facts.\n"
            "User input may be in English, Telugu, Tenglish, Hindi, Hinglish, or modern Gen-Z/internet slang; "
            "understand it natively and ALWAYS respond in clean, natural, speakable English plain text. "
            "Do NOT output JSON, markdown symbols (#, *, `, _), bullet lists, or URLs.\n\n"
            f"Active Memories:\n{mem_block}\n\n"
            f"Upcoming / Pending Reminders:\n{rem_block}"
        )
        if visual_context:
            sys_prompt += f"\n\n{visual_context}"

        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        if history:
            messages.extend(history[-6:])

        user_msg: dict[str, Any] = {
            "role": "user",
            "content": (prompt or "").strip() or "What do you see?",
        }
        if image_b64:
            user_msg["images"] = [image_b64]
        messages.append(user_msg)

        return self._chat(messages, temperature=0.2)

    def answer_guest(
        self,
        prompt: str,
        *,
        master_name: str = "Hardik",
        guest_names: list[str] | None = None,
        history: list[dict[str, str]] | None = None,
        now: datetime | None = None,
    ) -> str:
        """Answer general non-personal questions in Strict Guest Mode with zero private context."""
        time_ctx = build_local_time_context(now)
        guest_line = (
            f"Recognized guest(s) present: {', '.join(guest_names)}.\n"
            if guest_names
            else ""
        )
        sys_prompt = (
            "You are Dhatri, operating in Strict Guest Mode.\n"
            f"Your owner / master is {master_name}.\n"
            f"{guest_line}"
            f"{time_ctx}\n"
            "Answer only general, non-personal, or conversational questions. "
            f"Never disclose emails, schedules, reminders, notes, files, or private facts about {master_name}. "
            "If asked for personal or confidential info, politely say it requires the owner password.\n"
            "Respond in clean, concise, natural speakable English plain text without JSON, markdown, or URLs."
        )
        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        if history:
            messages.extend(history[-6:])
        messages.append({"role": "user", "content": (prompt or "").strip()})
        return self._chat(messages, temperature=0.2)

    def describe_image(self, image_b64: str, prompt: str | None = None) -> str:
        """Describe an image locally using multimodal `qwen3.5:2b`."""
        time_ctx = build_local_time_context()
        instruction = (
            prompt
            or "Summarize key visible details, text, people, and actionable information in plain text."
        )
        return self._chat(
            [
                {
                    "role": "system",
                    "content": (
                        f"You are Dhatri's offline vision analyst. {time_ctx} "
                        "Respond in clean plain text without markdown or URLs."
                    ),
                },
                {
                    "role": "user",
                    "content": instruction,
                    "images": [image_b64],
                },
            ],
            temperature=0.0,
        )
