"""Isolated Google Calendar & Tasks OAuth sync for Project Dhatri."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from brain.config import BrainConfig
from brain.db import parse_datetime_aware

SCOPES = [
    "https://www.googleapis.com/auth/calendar.events",
    "https://www.googleapis.com/auth/tasks",
]


@dataclass(frozen=True)
class SyncResult:
    """Outcome of a conditional Google Calendar/Tasks sync attempt."""

    synced: bool
    target: str | None = None  # "calendar" | "tasks" | None
    external_id: str | None = None
    skipped_reason: str | None = None


def choose_google_target(
    trigger_at: str | None,
    end_time: str | None,
) -> str:
    """Route timed events to Google Calendar and untimed/date-only tasks to Google Tasks."""
    if end_time:
        return "calendar"
    if not trigger_at:
        return "tasks"
    try:
        dt = parse_datetime_aware(trigger_at)
    except ValueError:
        return "tasks"
    if dt.hour == 0 and dt.minute == 0 and dt.second == 0 and "T" not in str(trigger_at):
        return "tasks"
    return "calendar"


class GoogleSyncClient:
    """Optional Google Calendar v3 + Tasks v1 sync client with safe no-op fallback."""

    def __init__(
        self,
        config: BrainConfig,
        *,
        calendar_service: Any | None = None,
        tasks_service: Any | None = None,
        allow_interactive_auth: bool = False,
    ) -> None:
        self.config = config
        self._calendar_service = calendar_service
        self._tasks_service = tasks_service
        self.allow_interactive_auth = allow_interactive_auth
        self.last_error: str | None = None

    def is_configured(self) -> bool:
        """Return True if local OAuth credentials or injected mock services exist."""
        if self._calendar_service is not None or self._tasks_service is not None:
            return True
        return (
            self.config.credentials_path.is_file()
            or self.config.token_path.is_file()
        )

    def _load_credentials(self) -> Any | None:
        if not self.is_configured():
            return None
        try:
            from google.auth.transport.requests import Request
            from google.oauth2.credentials import Credentials
            from google_auth_oauthlib.flow import InstalledAppFlow
        except ImportError as exc:  # pragma: no cover
            self.last_error = str(exc)
            return None

        creds = None
        if self.config.token_path.is_file():
            try:
                creds = Credentials.from_authorized_user_file(
                    str(self.config.token_path), SCOPES
                )
            except Exception as exc:
                self.last_error = str(exc)
                creds = None

        if creds and creds.valid:
            return creds

        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
                self._save_token(creds)
                return creds
            except Exception as exc:
                self.last_error = str(exc)
                creds = None

        if self.allow_interactive_auth and self.config.credentials_path.is_file():
            try:
                flow = InstalledAppFlow.from_client_secrets_file(
                    str(self.config.credentials_path), SCOPES
                )
                creds = flow.run_local_server(port=0)
                self._save_token(creds)
                return creds
            except Exception as exc:
                self.last_error = str(exc)
                return None

        return None

    def _save_token(self, creds: Any) -> None:
        try:
            self.config.token_path.parent.mkdir(parents=True, exist_ok=True)
            self.config.token_path.write_text(creds.to_json(), encoding="utf-8")
        except OSError as exc:
            self.last_error = str(exc)

    def authorize_interactive(self) -> bool:
        """Run one-time local OAuth browser consent flow and save `token.json`."""
        if not self.config.credentials_path.is_file():
            self.last_error = f"Missing {self.config.credentials_path}"
            return False
        prev = self.allow_interactive_auth
        self.allow_interactive_auth = True
        try:
            creds = self._load_credentials()
            return creds is not None and bool(getattr(creds, "valid", True))
        finally:
            self.allow_interactive_auth = prev

    def _get_services(self) -> tuple[Any | None, Any | None]:
        if self._calendar_service is not None or self._tasks_service is not None:
            return self._calendar_service, self._tasks_service
        creds = self._load_credentials()
        if creds is None:
            return None, None
        try:
            from googleapiclient.discovery import build

            cal = build("calendar", "v3", credentials=creds, cache_discovery=False)
            tasks = build("tasks", "v1", credentials=creds, cache_discovery=False)
            self._calendar_service = cal
            self._tasks_service = tasks
            return cal, tasks
        except Exception as exc:
            self.last_error = str(exc)
            return None, None

    def push_reminder(
        self,
        *,
        title: str,
        notes: str = "",
        trigger_at: str | None = None,
        end_time: str | None = None,
        sync_to_google: bool = True,
        raw_input: str = "",
    ) -> SyncResult:
        """Push reminder to Google Calendar or Tasks ONLY when permitted and configured."""
        if "#local" in (raw_input or "").lower():
            return SyncResult(synced=False, skipped_reason="hashtag_local")
        if not sync_to_google:
            return SyncResult(synced=False, skipped_reason="sync_disabled")
        if not self.is_configured():
            return SyncResult(synced=False, skipped_reason="missing_credentials")

        cal_svc, tasks_svc = self._get_services()
        target = choose_google_target(trigger_at, end_time)

        try:
            if target == "calendar" and cal_svc is not None and trigger_at:
                start_dt = parse_datetime_aware(trigger_at)
                end_dt = (
                    parse_datetime_aware(end_time)
                    if end_time
                    else start_dt + timedelta(
                        minutes=self.config.default_reminder_duration_minutes
                    )
                )
                body = {
                    "summary": title,
                    "description": notes,
                    "start": {"dateTime": start_dt.isoformat(timespec="seconds")},
                    "end": {"dateTime": end_dt.isoformat(timespec="seconds")},
                }
                created = cal_svc.events().insert(calendarId="primary", body=body).execute()
                event_id = str(created.get("id") or "")
                return SyncResult(
                    synced=bool(event_id), target="calendar", external_id=event_id or None
                )

            if tasks_svc is not None:
                task_body: dict[str, Any] = {"title": title}
                if notes:
                    task_body["notes"] = notes
                if trigger_at:
                    dt_utc = parse_datetime_aware(trigger_at).astimezone(timezone.utc)
                    task_body["due"] = dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
                created = tasks_svc.tasks().insert(tasklist="@default", body=task_body).execute()
                task_id = str(created.get("id") or "")
                ext_id = f"task:{task_id}" if task_id else None
                return SyncResult(
                    synced=bool(task_id), target="tasks", external_id=ext_id
                )

            return SyncResult(synced=False, skipped_reason="service_unavailable")
        except Exception as exc:
            self.last_error = str(exc)
            return SyncResult(synced=False, skipped_reason=f"sync_error: {exc}")
