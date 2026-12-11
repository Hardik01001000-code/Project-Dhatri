"""Dhatri_Inbox folder watcher & local-only document/image ingestion."""

from __future__ import annotations

import base64
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from brain.config import BrainConfig
from brain.db import BrainDatabase
from brain.local_clerk import LocalClerk

SUPPORTED_TEXT_EXTS = {".txt", ".md"}
SUPPORTED_PDF_EXTS = {".pdf"}
SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg"}
SUPPORTED_EXTS = SUPPORTED_TEXT_EXTS | SUPPORTED_PDF_EXTS | SUPPORTED_IMAGE_EXTS


def _extract_pdf_text(path: Path) -> str:
    import pymupdf

    chunks: list[str] = []
    with pymupdf.open(str(path)) as doc:
        for page in doc:
            text = page.get_text("text").strip()
            if text:
                chunks.append(text)
    return "\n\n".join(chunks).strip()


def _unique_destination(dest_dir: Path, filename: str) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    candidate = dest_dir / filename
    if not candidate.exists():
        return candidate
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return dest_dir / f"{stem}_{stamp}{suffix}"


def _wait_for_stable_file(path: Path, checks: int = 3, delay_sec: float = 0.15) -> None:
    """Wait briefly until a newly written file stops growing on Windows."""
    last_size = -1
    for _ in range(checks):
        if not path.exists():
            return
        try:
            size = path.stat().st_size
        except OSError:
            size = -1
        if size > 0 and size == last_size:
            return
        last_size = size
        time.sleep(delay_sec)


def _read_with_retry(reader_fn: Any, attempts: int = 5, delay_sec: float = 0.2) -> Any:
    """Retry file access briefly so Windows partial writes settle before reading."""
    last_exc: Exception | None = None
    for idx in range(attempts):
        try:
            return reader_fn()
        except PermissionError as exc:
            last_exc = exc
            if idx < attempts - 1:
                time.sleep(delay_sec)
    if last_exc is not None:
        raise last_exc
    return None


class _InboxEventHandler(FileSystemEventHandler):
    """Watchdog event handler routing newly dropped inbox files."""

    def __init__(self, service: InboxIngestionService) -> None:
        super().__init__()
        self._service = service

    def on_created(self, event) -> None:  # type: ignore[override]
        if not event.is_directory:
            self._service.process_file(Path(event.src_path))

    def on_modified(self, event) -> None:  # type: ignore[override]
        if not event.is_directory:
            self._service.process_file(Path(event.src_path))

    def on_moved(self, event) -> None:  # type: ignore[override]
        if not event.is_directory:
            self._service.process_file(Path(event.dest_path))


class InboxIngestionService:
    """Watches `Dhatri_Inbox/` strictly offline and moves processed files to `processed/`."""

    def __init__(
        self,
        config: BrainConfig,
        db: BrainDatabase,
        local_clerk: LocalClerk,
    ) -> None:
        self.config = config
        self.db = db
        self.local_clerk = local_clerk
        self._lock = threading.Lock()
        self._observer: Observer | None = None
        self._in_flight: set[Path] = set()

    def _is_processable(self, path: Path) -> bool:
        try:
            resolved = path.resolve()
            processed_root = self.config.processed_dir.resolve()
            if processed_root in resolved.parents or resolved == processed_root:
                return False
        except OSError:
            return False
        if not path.is_file():
            return False
        if path.name.startswith(".") or path.suffix.lower() not in SUPPORTED_EXTS:
            return False
        return True

    def process_file(self, file_path: str | Path) -> dict[str, Any] | None:
        """Extract content strictly offline via LocalClerk, store in SQLite, and move to processed/."""
        path = Path(file_path)
        if not self._is_processable(path):
            return None

        resolved = path.resolve()
        with self._lock:
            if resolved in self._in_flight:
                return None
            self._in_flight.add(resolved)

        try:
            _wait_for_stable_file(path)
            ext = path.suffix.lower()
            image_b64: str | None = None
            extracted_text = ""

            if ext in SUPPORTED_TEXT_EXTS:
                extracted_text = _read_with_retry(
                    lambda: path.read_text(encoding="utf-8", errors="replace").strip()
                )
            elif ext in SUPPORTED_PDF_EXTS:
                extracted_text = _read_with_retry(lambda: _extract_pdf_text(path))
            elif ext in SUPPORTED_IMAGE_EXTS:
                raw_bytes = _read_with_retry(lambda: path.read_bytes())
                image_b64 = base64.b64encode(raw_bytes).decode("ascii")
                try:
                    extracted_text = self.local_clerk.describe_image(
                        image_b64,
                        prompt=f"Extract any text, schedule details, facts, or notes from {path.name}.",
                    )
                except Exception:
                    extracted_text = f"Dropped image {path.name}"

            saved_ids: list[int] = []
            if extracted_text or image_b64:
                saved_ids = self._persist_content(
                    filename=path.name,
                    text=extracted_text,
                    image_b64=image_b64,
                )

            dest = _unique_destination(self.config.processed_dir, path.name)
            _read_with_retry(lambda: shutil.move(str(path), str(dest)))
            return {
                "file": path.name,
                "moved_to": str(dest),
                "stored_ids": saved_ids,
                "characters": len(extracted_text),
            }
        finally:
            with self._lock:
                self._in_flight.discard(resolved)

    def _persist_content(
        self,
        *,
        filename: str,
        text: str,
        image_b64: str | None = None,
    ) -> list[int]:
        """Extract structured facts/ephemeral/reminders locally; never calls CloudThinker."""
        stored: list[int] = []
        actions = []
        try:
            extraction = self.local_clerk.extract_intent_and_actions(
                f"Ingest inbox file '{filename}':\n{text}",
                image_b64=image_b64,
            )
            actions = extraction.actions
        except Exception:
            actions = []

        if not actions and text:
            emb = self.local_clerk.embed(text[:1000])
            fact_id = self.db.upsert_fact(
                key=f"inbox_{Path(filename).stem}",
                content=text[:4000],
                category="inbox",
                embedding=emb,
            )
            return [fact_id]

        for act in actions:
            emb = self.local_clerk.embed(f"{act.title}: {act.content}".strip(": "))
            if act.type == "reminder" and act.trigger_at:
                rem_id, _ = self.db.add_reminder(
                    title=act.title or filename,
                    notes=act.content,
                    trigger_at=act.trigger_at,
                    end_time=act.end_time,
                    sync_to_google=False,
                )
                stored.append(rem_id)
            elif act.type == "ephemeral" and act.expires_at:
                eph_id = self.db.add_ephemeral(
                    act.content, expires_at=act.expires_at, embedding=emb
                )
                stored.append(eph_id)
            else:
                fact_id = self.db.upsert_fact(
                    key=act.title or f"inbox_{Path(filename).stem}",
                    content=act.content or text[:4000],
                    category="inbox",
                    embedding=emb,
                )
                stored.append(fact_id)
        return stored

    def scan_existing(self) -> list[dict[str, Any]]:
        """Process any files already waiting in `Dhatri_Inbox/`."""
        self.config.ensure_directories()
        results: list[dict[str, Any]] = []
        for entry in sorted(self.config.inbox_dir.iterdir()):
            if self._is_processable(entry):
                res = self.process_file(entry)
                if res:
                    results.append(res)
        return results

    def start(self, scan_on_start: bool = True) -> None:
        self.config.ensure_directories()
        if scan_on_start:
            self.scan_existing()
        if self._observer is not None:
            return
        observer = Observer()
        observer.schedule(
            _InboxEventHandler(self),
            str(self.config.inbox_dir),
            recursive=False,
        )
        observer.daemon = True
        observer.start()
        self._observer = observer

    def stop(self) -> None:
        observer = self._observer
        self._observer = None
        if observer is not None:
            observer.stop()
            observer.join(timeout=3.0)
