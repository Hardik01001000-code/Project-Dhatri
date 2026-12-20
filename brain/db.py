"""Local SQLite storage for Project Dhatri (`brain/dhatri.db`).

Uses FTS5 (keyword search) and sqlite-vec (vector search) across three strict tables:
1. facts      — permanent, versioned key-value/text facts (unique key overwrite)
2. ephemeral  — date-bound context with mandatory auto-expiry
3. reminders  — actionable schedules/alerts with overlap & Google sync support

Zero-Hallucination Rule:
Every memory retrieval query MUST include:
    WHERE expires_at IS NULL OR expires_at > CURRENT_TIMESTAMP
so expired rows never reach the LLM context.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
import struct
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence

try:
    import sqlite_vec
except ImportError:  # pragma: no cover - verified during runtime setup
    sqlite_vec = None  # type: ignore[assignment]


DEFAULT_EMBED_DIM = 768
# Include Telugu and Devanagari combining vowel marks so FTS5 queries stay whole words.
_FTS_TOKEN_RE = re.compile(r"(?:[^\W_]|[\u0900-\u097F\u0C00-\u0C7F])+", re.UNICODE)


def serialize_embedding(embedding: Sequence[float] | None, dim: int = DEFAULT_EMBED_DIM) -> bytes | None:
    """Serialize float sequence to little-endian float32 BLOB for SQLite / sqlite-vec."""
    if not embedding:
        return None
    if len(embedding) != dim:
        raise ValueError(f"Expected {dim}-dimensional embedding, got {len(embedding)}")
    return struct.pack(f"<{dim}f", *(float(v) for v in embedding))


def deserialize_embedding(blob: bytes | None) -> list[float] | None:
    """Deserialize little-endian float32 BLOB back to a Python float list."""
    if not blob:
        return None
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def parse_datetime_aware(raw_dt: str | datetime) -> datetime:
    """Parse an ISO-8601 string or datetime into a timezone-aware datetime (local tz fallback)."""
    if isinstance(raw_dt, datetime):
        dt = raw_dt
    else:
        cleaned = str(raw_dt).strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        local_tz = datetime.now().astimezone().tzinfo
        dt = dt.replace(tzinfo=local_tz)
    return dt


def to_sqlite_utc(raw_dt: str | datetime) -> str:
    """Normalize any datetime or ISO-8601 string to SQLite UTC 'YYYY-MM-DD HH:MM:SS'."""
    dt_utc = parse_datetime_aware(raw_dt).astimezone(timezone.utc)
    return dt_utc.strftime("%Y-%m-%d %H:%M:%S")


def to_iso_aware(raw_dt: str | datetime) -> str:
    """Normalize any datetime or ISO-8601 string to an offset-aware ISO-8601 string."""
    return parse_datetime_aware(raw_dt).isoformat(timespec="seconds")


def _build_fts_query(raw_query: str) -> str:
    """Build a safe OR FTS5 match expression from arbitrary user text."""
    tokens = [tok for tok in _FTS_TOKEN_RE.findall(raw_query or "") if len(tok) >= 2]
    if not tokens:
        return ""
    deduped = list(dict.fromkeys(tokens[:12]))
    return " OR ".join(f'"{tok}"' for tok in deduped)


def _normalize_fact_key(raw_key: str) -> str:
    cleaned = (raw_key or "").strip().lower()
    slug = re.sub(r"[^a-z0-9_]+", "_", cleaned).strip("_")
    if slug:
        return slug
    if cleaned:
        digest = hashlib.sha1(cleaned.encode("utf-8")).hexdigest()[:10]
        return f"fact_{digest}"
    return "fact"


class BrainDatabase:
    """Thread-safe SQLite + FTS5 + sqlite-vec repository for `brain/dhatri.db`."""

    def __init__(self, db_path: str | Path, embed_dim: int = DEFAULT_EMBED_DIM) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embed_dim = int(embed_dim)
        self._lock = threading.RLock()
        self.vec_enabled = False
        self._conn = self._connect()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        if sqlite_vec is not None and hasattr(conn, "enable_load_extension"):
            try:
                conn.enable_load_extension(True)
                sqlite_vec.load(conn)
                conn.enable_load_extension(False)
                self.vec_enabled = True
            except Exception:
                try:
                    conn.enable_load_extension(False)
                except Exception:
                    pass
                self.vec_enabled = False
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key TEXT UNIQUE NOT NULL,
                    content TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    embedding BLOB
                );

                CREATE TABLE IF NOT EXISTS ephemeral (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    expires_at TEXT NOT NULL,
                    embedding BLOB
                );

                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    trigger_at TEXT NOT NULL,
                    end_time TEXT,
                    recurrence TEXT,
                    status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending', 'done')),
                    sync_to_google INTEGER NOT NULL DEFAULT 0,
                    google_event_id TEXT
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
                    key, content, category, content='facts', content_rowid='id'
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS ephemeral_fts USING fts5(
                    content, content='ephemeral', content_rowid='id'
                );

                CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
                    INSERT INTO facts_fts(rowid, key, content, category)
                    VALUES (new.id, new.key, new.content, new.category);
                END;

                CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
                    INSERT INTO facts_fts(facts_fts, rowid, key, content, category)
                    VALUES ('delete', old.id, old.key, old.content, old.category);
                END;

                CREATE TRIGGER IF NOT EXISTS facts_au AFTER UPDATE ON facts BEGIN
                    INSERT INTO facts_fts(facts_fts, rowid, key, content, category)
                    VALUES ('delete', old.id, old.key, old.content, old.category);
                    INSERT INTO facts_fts(rowid, key, content, category)
                    VALUES (new.id, new.key, new.content, new.category);
                END;

                CREATE TRIGGER IF NOT EXISTS ephemeral_ai AFTER INSERT ON ephemeral BEGIN
                    INSERT INTO ephemeral_fts(rowid, content)
                    VALUES (new.id, new.content);
                END;

                CREATE TRIGGER IF NOT EXISTS ephemeral_ad AFTER DELETE ON ephemeral BEGIN
                    INSERT INTO ephemeral_fts(ephemeral_fts, rowid, content)
                    VALUES ('delete', old.id, old.content);
                END;

                CREATE TRIGGER IF NOT EXISTS ephemeral_au AFTER UPDATE ON ephemeral BEGIN
                    INSERT INTO ephemeral_fts(ephemeral_fts, rowid, content)
                    VALUES ('delete', old.id, old.content);
                    INSERT INTO ephemeral_fts(rowid, content)
                    VALUES (new.id, new.content);
                END;
                """
            )
            if self.vec_enabled:
                cur.execute(
                    f"CREATE VIRTUAL TABLE IF NOT EXISTS facts_vec USING vec0("
                    f"embedding float[{self.embed_dim}])"
                )
                cur.execute(
                    f"CREATE VIRTUAL TABLE IF NOT EXISTS ephemeral_vec USING vec0("
                    f"embedding float[{self.embed_dim}])"
                )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------ #
    # Facts (Permanent, Versioned Key-Value / Text)
    # ------------------------------------------------------------------ #
    def upsert_fact(
        self,
        key: str,
        content: str,
        category: str = "general",
        embedding: Sequence[float] | None = None,
    ) -> int:
        """Insert or overwrite an existing fact by key without creating duplicates."""
        norm_key = _normalize_fact_key(key)
        blob = serialize_embedding(embedding, self.embed_dim)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO facts (key, content, category, updated_at, embedding)
                VALUES (?, ?, ?, CURRENT_TIMESTAMP, ?)
                ON CONFLICT(key) DO UPDATE SET
                    content = excluded.content,
                    category = excluded.category,
                    updated_at = CURRENT_TIMESTAMP,
                    embedding = COALESCE(excluded.embedding, facts.embedding)
                """,
                (norm_key, content.strip(), (category or "general").strip(), blob),
            )
            row = self._conn.execute(
                "SELECT id FROM facts WHERE key = ?", (norm_key,)
            ).fetchone()
            fact_id = int(row["id"])
            if self.vec_enabled and blob is not None:
                self._conn.execute("DELETE FROM facts_vec WHERE rowid = ?", (fact_id,))
                self._conn.execute(
                    "INSERT INTO facts_vec(rowid, embedding) VALUES (?, ?)",
                    (fact_id, blob),
                )
            self._conn.commit()
            return fact_id

    def get_fact_by_key(self, key: str) -> dict[str, Any] | None:
        norm_key = _normalize_fact_key(key)
        with self._lock:
            row = self._conn.execute(
                """
                SELECT id, key, content, category, updated_at, expires_at
                FROM (
                    SELECT id, key, content, category, updated_at, NULL AS expires_at
                    FROM facts
                    WHERE key = ?
                )
                WHERE expires_at IS NULL OR expires_at > CURRENT_TIMESTAMP
                """,
                (norm_key,),
            ).fetchone()
            return dict(row) if row else None

    def list_facts(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, key, content, category, updated_at, expires_at
                FROM (
                    SELECT id, key, content, category, updated_at, NULL AS expires_at
                    FROM facts
                )
                WHERE expires_at IS NULL OR expires_at > CURRENT_TIMESTAMP
                ORDER BY updated_at DESC, id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    def list_fact_entities(self) -> list[str]:
        """Return distinct keys and content phrases from facts for firewall entity matching."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT key, content FROM facts"
            ).fetchall()
        entities: list[str] = []
        seen: set[str] = set()
        for row in rows:
            for candidate in (
                str(row["key"]).replace("_", " "),
                str(row["key"]),
                str(row["content"]),
            ):
                cleaned = candidate.strip()
                if len(cleaned) >= 3 and cleaned.lower() not in seen:
                    seen.add(cleaned.lower())
                    entities.append(cleaned)
        return entities

    # ------------------------------------------------------------------ #
    # Ephemeral Memories (Mandatory Auto-Expiry)
    # ------------------------------------------------------------------ #
    def add_ephemeral(
        self,
        content: str,
        expires_at: str | datetime,
        embedding: Sequence[float] | None = None,
        created_at: str | datetime | None = None,
    ) -> int:
        """Store date-bound ephemeral context with mandatory UTC normalized expiry."""
        if not expires_at:
            raise ValueError("ephemeral entries require a non-empty expires_at timestamp")
        exp_utc = to_sqlite_utc(expires_at)
        created_utc = (
            to_sqlite_utc(created_at)
            if created_at is not None
            else datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        )
        blob = serialize_embedding(embedding, self.embed_dim)
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO ephemeral (content, created_at, expires_at, embedding)
                VALUES (?, ?, ?, ?)
                """,
                (content.strip(), created_utc, exp_utc, blob),
            )
            eph_id = int(cur.lastrowid)
            if self.vec_enabled and blob is not None:
                self._conn.execute(
                    "INSERT INTO ephemeral_vec(rowid, embedding) VALUES (?, ?)",
                    (eph_id, blob),
                )
            self._conn.commit()
            return eph_id

    def list_active_ephemeral(self, limit: int = 100) -> list[dict[str, Any]]:
        """Return only unexpired ephemeral memories."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, content, created_at, expires_at
                FROM ephemeral
                WHERE expires_at IS NULL OR expires_at > CURRENT_TIMESTAMP
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    def purge_expired_ephemeral(self) -> int:
        """Permanently delete expired ephemeral rows and their FTS5/vector entries."""
        with self._lock:
            expired_rows = self._conn.execute(
                """
                SELECT id FROM ephemeral
                WHERE expires_at IS NOT NULL AND expires_at <= CURRENT_TIMESTAMP
                """
            ).fetchall()
            if not expired_rows:
                return 0
            ids = [(int(r["id"]),) for r in expired_rows]
            if self.vec_enabled:
                self._conn.executemany("DELETE FROM ephemeral_vec WHERE rowid = ?", ids)
            cur = self._conn.execute(
                """
                DELETE FROM ephemeral
                WHERE expires_at IS NOT NULL AND expires_at <= CURRENT_TIMESTAMP
                """
            )
            self._conn.commit()
            return int(cur.rowcount)

    # ------------------------------------------------------------------ #
    # Hybrid Memory Retrieval (FTS5 + sqlite-vec with Zero-Hallucination)
    # ------------------------------------------------------------------ #
    def search_memories(
        self,
        query_text: str,
        query_embedding: Sequence[float] | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Hybrid FTS5 + sqlite-vec memory search enforcing expiry filtering."""
        limit = max(1, int(top_k))
        fts_expr = _build_fts_query(query_text)
        query_blob = serialize_embedding(query_embedding, self.embed_dim)
        scores: dict[tuple[str, int], dict[str, Any]] = {}

        def _add_hit(source: str, row: sqlite3.Row, rank: int, weight: float = 1.0) -> None:
            key = (source, int(row["id"]))
            rrf = weight / (60.0 + rank)
            if key not in scores:
                item = dict(row)
                item["source"] = source
                item["score"] = rrf
                scores[key] = item
            else:
                scores[key]["score"] += rrf

        with self._lock:
            if fts_expr:
                fact_fts_rows = self._conn.execute(
                    """
                    SELECT id, key, content, category, timestamp, expires_at
                    FROM (
                        SELECT f.id, f.key, f.content, f.category,
                               f.updated_at AS timestamp, NULL AS expires_at,
                               bm25(facts_fts) AS rank_score
                        FROM facts_fts
                        JOIN facts f ON f.id = facts_fts.rowid
                        WHERE facts_fts MATCH ?
                    )
                    WHERE expires_at IS NULL OR expires_at > CURRENT_TIMESTAMP
                    ORDER BY rank_score
                    LIMIT ?
                    """,
                    (fts_expr, limit * 2),
                ).fetchall()
                for idx, row in enumerate(fact_fts_rows, start=1):
                    _add_hit("fact", row, idx)

                eph_fts_rows = self._conn.execute(
                    """
                    SELECT e.id, NULL AS key, e.content, 'ephemeral' AS category,
                           e.created_at AS timestamp, e.expires_at
                    FROM ephemeral_fts
                    JOIN ephemeral e ON e.id = ephemeral_fts.rowid
                    WHERE ephemeral_fts MATCH ?
                      AND (e.expires_at IS NULL OR e.expires_at > CURRENT_TIMESTAMP)
                    ORDER BY bm25(ephemeral_fts)
                    LIMIT ?
                    """,
                    (fts_expr, limit * 2),
                ).fetchall()
                for idx, row in enumerate(eph_fts_rows, start=1):
                    _add_hit("ephemeral", row, idx)

            if self.vec_enabled and query_blob is not None:
                k_fetch = max(limit * 4, 20)
                fact_vec_rows = self._conn.execute(
                    """
                    WITH knn AS (
                        SELECT rowid, distance
                        FROM facts_vec
                        WHERE embedding MATCH ? AND k = ?
                        ORDER BY distance
                    )
                    SELECT id, key, content, category, timestamp, expires_at
                    FROM (
                        SELECT f.id, f.key, f.content, f.category,
                               f.updated_at AS timestamp, NULL AS expires_at,
                               knn.distance AS vec_dist
                        FROM knn
                        JOIN facts f ON f.id = knn.rowid
                    )
                    WHERE expires_at IS NULL OR expires_at > CURRENT_TIMESTAMP
                    ORDER BY vec_dist
                    LIMIT ?
                    """,
                    (query_blob, k_fetch, limit * 2),
                ).fetchall()
                for idx, row in enumerate(fact_vec_rows, start=1):
                    _add_hit("fact", row, idx)

                eph_vec_rows = self._conn.execute(
                    """
                    WITH knn AS (
                        SELECT rowid, distance
                        FROM ephemeral_vec
                        WHERE embedding MATCH ? AND k = ?
                        ORDER BY distance
                    )
                    SELECT e.id, NULL AS key, e.content, 'ephemeral' AS category,
                           e.created_at AS timestamp, e.expires_at
                    FROM knn
                    JOIN ephemeral e ON e.id = knn.rowid
                    WHERE e.expires_at IS NULL OR e.expires_at > CURRENT_TIMESTAMP
                    ORDER BY knn.distance
                    LIMIT ?
                    """,
                    (query_blob, k_fetch, limit * 2),
                ).fetchall()
                for idx, row in enumerate(eph_vec_rows, start=1):
                    _add_hit("ephemeral", row, idx)

            # Fallback recent unexpired entries when FTS/vec yields nothing
            if not scores:
                recent_rows = self._conn.execute(
                    """
                    SELECT * FROM (
                        SELECT id, 'fact' AS source, key, content, category,
                               updated_at AS timestamp, NULL AS expires_at
                        FROM facts
                        UNION ALL
                        SELECT id, 'ephemeral' AS source, NULL AS key, content,
                               'ephemeral' AS category, created_at AS timestamp, expires_at
                        FROM ephemeral
                    )
                    WHERE expires_at IS NULL OR expires_at > CURRENT_TIMESTAMP
                    ORDER BY timestamp DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
                return [dict(r) for r in recent_rows]

        ranked = sorted(scores.values(), key=lambda x: float(x["score"]), reverse=True)
        return ranked[:limit]

    def clear_memories(self) -> int:
        """Delete all facts and ephemeral rows (used by Settings -> Clear Memory)."""
        with self._lock:
            f_cnt = self._conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
            e_cnt = self._conn.execute("SELECT COUNT(*) FROM ephemeral").fetchone()[0]
            if self.vec_enabled:
                self._conn.execute("DELETE FROM facts_vec")
                self._conn.execute("DELETE FROM ephemeral_vec")
            self._conn.execute("DELETE FROM facts")
            self._conn.execute("DELETE FROM ephemeral")
            self._conn.commit()
            return int(f_cnt + e_cnt)

    # ------------------------------------------------------------------ #
    # Reminders & Schedule Overlap Detection
    # ------------------------------------------------------------------ #
    def find_overlapping_reminders(
        self,
        trigger_at: str | datetime,
        end_time: str | datetime | None = None,
        default_duration_minutes: int = 30,
        exclude_id: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return pending reminders whose time window overlaps [trigger_at, end_time]."""
        start_a = parse_datetime_aware(trigger_at)
        end_a = (
            parse_datetime_aware(end_time)
            if end_time is not None
            else start_a + timedelta(minutes=default_duration_minutes)
        )
        if end_a <= start_a:
            end_a = start_a + timedelta(minutes=default_duration_minutes)

        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, title, notes, trigger_at, end_time, recurrence, status,
                       sync_to_google, google_event_id
                FROM reminders
                WHERE status = 'pending'
                ORDER BY trigger_at ASC
                """
            ).fetchall()

        conflicts: list[dict[str, Any]] = []
        for row in rows:
            if exclude_id is not None and int(row["id"]) == exclude_id:
                continue
            try:
                start_b = parse_datetime_aware(row["trigger_at"])
                end_b = (
                    parse_datetime_aware(row["end_time"])
                    if row["end_time"]
                    else start_b + timedelta(minutes=default_duration_minutes)
                )
                if end_b <= start_b:
                    end_b = start_b + timedelta(minutes=default_duration_minutes)
            except ValueError:
                continue

            if start_a < end_b and start_b < end_a:
                conflicts.append(dict(row))
        return conflicts

    def add_reminder(
        self,
        title: str,
        trigger_at: str | datetime,
        notes: str = "",
        end_time: str | datetime | None = None,
        recurrence: str | None = None,
        sync_to_google: bool = False,
        google_event_id: str | None = None,
        default_duration_minutes: int = 30,
    ) -> tuple[int, list[dict[str, Any]]]:
        """Check time overlaps, persist reminder regardless, and return (id, conflicts)."""
        iso_start = to_iso_aware(trigger_at)
        iso_end = to_iso_aware(end_time) if end_time is not None else None
        conflicts = self.find_overlapping_reminders(
            iso_start,
            iso_end,
            default_duration_minutes=default_duration_minutes,
        )
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO reminders (
                    title, notes, trigger_at, end_time, recurrence,
                    status, sync_to_google, google_event_id
                )
                VALUES (?, ?, ?, ?, ?, 'pending', ?, ?)
                """,
                (
                    title.strip(),
                    (notes or "").strip(),
                    iso_start,
                    iso_end,
                    recurrence.strip().lower() if recurrence else None,
                    1 if sync_to_google else 0,
                    google_event_id,
                ),
            )
            rem_id = int(cur.lastrowid)
            self._conn.commit()
            return rem_id, conflicts

    def update_reminder_google_id(self, reminder_id: int, google_event_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE reminders SET google_event_id = ? WHERE id = ?",
                (google_event_id, int(reminder_id)),
            )
            self._conn.commit()

    def get_due_reminders(
        self, now: datetime | None = None
    ) -> list[dict[str, Any]]:
        """Return pending reminders whose trigger_at <= now."""
        now_dt = parse_datetime_aware(now or datetime.now().astimezone())
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, title, notes, trigger_at, end_time, recurrence, status,
                       sync_to_google, google_event_id
                FROM reminders
                WHERE status = 'pending'
                ORDER BY trigger_at ASC
                """
            ).fetchall()
        due: list[dict[str, Any]] = []
        for row in rows:
            try:
                trig = parse_datetime_aware(row["trigger_at"])
            except ValueError:
                continue
            if trig <= now_dt:
                due.append(dict(row))
        return due

    def list_reminders(self, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            if status:
                rows = self._conn.execute(
                    """
                    SELECT id, title, notes, trigger_at, end_time, recurrence, status,
                           sync_to_google, google_event_id
                    FROM reminders
                    WHERE status = ?
                    ORDER BY trigger_at ASC
                    LIMIT ?
                    """,
                    (status, int(limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT id, title, notes, trigger_at, end_time, recurrence, status,
                           sync_to_google, google_event_id
                    FROM reminders
                    ORDER BY trigger_at ASC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
            return [dict(r) for r in rows]

    def mark_reminder_done(self, reminder_id: int) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE reminders SET status = 'done' WHERE id = ?",
                (int(reminder_id),),
            )
            self._conn.commit()

    def advance_recurring_reminder(
        self,
        reminder_id: int,
        next_trigger_at: str | datetime,
        next_end_time: str | datetime | None = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE reminders
                SET trigger_at = ?, end_time = ?, status = 'pending'
                WHERE id = ?
                """,
                (
                    to_iso_aware(next_trigger_at),
                    to_iso_aware(next_end_time) if next_end_time else None,
                    int(reminder_id),
                ),
            )
            self._conn.commit()

    def get_stats(self) -> dict[str, int | bool]:
        with self._lock:
            facts_cnt = self._conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
            eph_cnt = self._conn.execute(
                """
                SELECT COUNT(*) FROM ephemeral
                WHERE expires_at IS NULL OR expires_at > CURRENT_TIMESTAMP
                """
            ).fetchone()[0]
            pending_cnt = self._conn.execute(
                "SELECT COUNT(*) FROM reminders WHERE status = 'pending'"
            ).fetchone()[0]
        return {
            "facts_count": int(facts_cnt),
            "ephemeral_count": int(eph_cnt),
            "pending_reminders_count": int(pending_cnt),
            "vec_enabled": self.vec_enabled,
        }
