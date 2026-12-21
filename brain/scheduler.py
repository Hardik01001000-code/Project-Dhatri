"""Background scheduler: 60s reminder poller (`winotify` + speak) & daily janitor."""

from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta
from typing import Any, Callable

from brain.config import BrainConfig
from brain.db import BrainDatabase, parse_datetime_aware


def _send_windows_toast(title: str, message: str) -> bool:
    """Display a native Windows toast notification via `winotify` cleanly."""
    try:
        from winotify import Notification

        toast = Notification(
            app_id="Project Dhatri",
            title=title,
            msg=message or "Scheduled reminder is due.",
            duration="short",
        )
        toast.show()
        return True
    except Exception:
        return False


def _next_recurrence(
    trigger_at: str,
    end_time: str | None,
    recurrence: str,
) -> tuple[str, str | None] | None:
    start_dt = parse_datetime_aware(trigger_at)
    end_dt = parse_datetime_aware(end_time) if end_time else None
    rec = (recurrence or "").strip().lower()
    if rec == "daily":
        delta = timedelta(days=1)
    elif rec == "weekly":
        delta = timedelta(weeks=1)
    elif rec == "monthly":
        delta = timedelta(days=30)
    elif rec == "hourly":
        delta = timedelta(hours=1)
    else:
        return None
    next_start = start_dt + delta
    next_end = (end_dt + delta) if end_dt else None
    return (
        next_start.isoformat(timespec="seconds"),
        next_end.isoformat(timespec="seconds") if next_end else None,
    )


class BrainScheduler:
    """Polls due reminders every 60s and runs daily janitor cleanup on `ephemeral`."""

    def __init__(
        self,
        config: BrainConfig,
        db: BrainDatabase,
        *,
        speak_callback: Callable[[str], None] | None = None,
        toast_sender: Callable[[str, str], bool] | None = None,
        can_announce_callback: Callable[[], bool] | None = None,
    ) -> None:
        self.config = config
        self.db = db
        self._speak_callback = speak_callback
        self._toast_sender = toast_sender or _send_windows_toast
        self._can_announce_callback = can_announce_callback
        self._deferred_lock = threading.Lock()
        self._deferred_ids: set[int] = set()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_janitor_monotonic = 0.0

    def set_speak_callback(self, callback: Callable[[str], None] | None) -> None:
        self._speak_callback = callback

    def set_can_announce_callback(self, callback: Callable[[], bool] | None) -> None:
        self._can_announce_callback = callback

    def get_deferred_count(self) -> int:
        """Return count of due reminders currently held silently until Master is verified."""
        with self._deferred_lock:
            return len(self._deferred_ids)

    def _is_announcement_allowed(self) -> bool:
        if self._can_announce_callback is None:
            return True
        try:
            return bool(self._can_announce_callback())
        except Exception:
            return False

    def flush_if_authorized(self, now: datetime | None = None) -> list[dict[str, Any]]:
        """Immediately announce silently queued reminders once Master is authorized."""
        if not self._is_announcement_allowed():
            return []
        return self.poll_once(now=now)

    def poll_once(self, now: datetime | None = None) -> list[dict[str, Any]]:
        """Check for due pending reminders, hold silently if locked, else notify & advance."""
        due_list = self.db.get_due_reminders(now=now)
        if not due_list:
            with self._deferred_lock:
                self._deferred_ids.clear()
            return []

        if not self._is_announcement_allowed():
            with self._deferred_lock:
                self._deferred_ids = {int(rem["id"]) for rem in due_list}
            return []

        fired: list[dict[str, Any]] = []
        for rem in due_list:
            rem_id = int(rem["id"])
            title = str(rem.get("title") or "Reminder").strip()
            notes = str(rem.get("notes") or "").strip()
            announcement = f"Reminder: {title}." + (f" {notes}" if notes else "")

            if self.config.enable_toast_notifications:
                self._toast_sender(f"Dhatri Reminder: {title}", notes or title)

            if self._speak_callback is not None:
                try:
                    self._speak_callback(announcement)
                except Exception:
                    pass

            rec = rem.get("recurrence")
            advanced = (
                _next_recurrence(rem["trigger_at"], rem.get("end_time"), str(rec))
                if rec
                else None
            )
            if advanced is not None:
                self.db.advance_recurring_reminder(rem_id, advanced[0], advanced[1])
            else:
                self.db.mark_reminder_done(rem_id)
            with self._deferred_lock:
                self._deferred_ids.discard(rem_id)
            fired.append(rem)
        return fired

    def run_janitor(self) -> int:
        """Permanently purge expired `ephemeral` rows from SQLite, FTS5, and sqlite-vec."""
        purged = self.db.purge_expired_ephemeral()
        self._last_janitor_monotonic = time.monotonic()
        return purged

    def _run_loop(self) -> None:
        self.run_janitor()
        poll_interval = max(1, int(self.config.scheduler_poll_seconds))
        janitor_interval = max(60, int(self.config.janitor_interval_seconds))

        while not self._stop_event.is_set():
            try:
                self.poll_once()
                if (time.monotonic() - self._last_janitor_monotonic) >= janitor_interval:
                    self.run_janitor()
            except Exception as exc:
                print(f"[Brain Scheduler] Error during poll/janitor cycle: {exc}")
            if self._stop_event.wait(timeout=poll_interval):
                break

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            daemon=True,
            name="dhatri-brain-scheduler",
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
