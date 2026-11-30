"""Session-scoped conversation memory for V.

The database lives exclusively in SQLite's in-memory database. Nothing in this
module is written to disk. The class also exposes a small list-like interface
so the existing application can migrate from its global chat_history list
without needing a risky all-at-once rewrite.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Union


SliceArg = Union[int, slice]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _safe_tokens(query: str) -> List[str]:
    """Return Unicode words suitable for an FTS5 MATCH expression."""
    return re.findall(r"[\w'-]+", str(query or ""), flags=re.UNICODE)


class SessionMemory:
    """Thread-safe, in-memory store for one active V conversation session.

    The class intentionally does not accept a filesystem path. A process
    restart creates a fresh empty session by design.

    List compatibility:
        memory.append({"role": "user", "content": "..."})
        memory[-12:]
        len(memory)
        memory.clear()

    New code should prefer append_message(), snapshot_messages(),
    search_messages(), append_event(), and append_episode().
    """

    VALID_ROLES = frozenset({"user", "assistant", "system", "tool"})

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(
            ":memory:",
            check_same_thread=False,
            isolation_level="DEFERRED",
        )
        self._connection.row_factory = sqlite3.Row
        self._closed = False
        self._session_id = str(uuid.uuid4())
        self._fts_messages = False
        self._fts_events = False
        self._fts_episodes = False
        self._create_schema()

    @property
    def session_id(self) -> str:
        with self._lock:
            self._ensure_open()
            return self._session_id

    @property
    def fts_available(self) -> bool:
        return self._fts_messages

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("SessionMemory is closed")

    def _create_schema(self) -> None:
        with self._lock:
            self._ensure_open()
            self._connection.executescript(
                """
                CREATE TABLE messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_uid TEXT NOT NULL UNIQUE,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source TEXT NOT NULL,
                    visible INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE INDEX idx_messages_session_order
                    ON messages(session_id, id);

                CREATE TABLE events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_uid TEXT NOT NULL UNIQUE,
                    session_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    source TEXT NOT NULL,
                    related_message_uid TEXT,
                    created_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE INDEX idx_events_session_order
                    ON events(session_id, id);

                CREATE TABLE episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    episode_uid TEXT NOT NULL UNIQUE,
                    session_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    started_at TEXT,
                    ended_at TEXT,
                    status TEXT NOT NULL DEFAULT 'open',
                    source_message_uids_json TEXT NOT NULL DEFAULT '[]',
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX idx_episodes_session_order
                    ON episodes(session_id, id);
                """
            )
            self._create_fts_tables()

    def _create_fts_tables(self) -> None:
        """Enable FTS5 when available; LIKE search remains the safe fallback."""
        try:
            self._connection.executescript(
                """
                CREATE VIRTUAL TABLE message_fts USING fts5(
                    content,
                    content='messages',
                    content_rowid='id',
                    tokenize='unicode61'
                );

                CREATE TRIGGER messages_ai AFTER INSERT ON messages BEGIN
                    INSERT INTO message_fts(rowid, content)
                    VALUES (new.id, new.content);
                END;

                CREATE TRIGGER messages_ad AFTER DELETE ON messages BEGIN
                    INSERT INTO message_fts(message_fts, rowid, content)
                    VALUES ('delete', old.id, old.content);
                END;

                CREATE TRIGGER messages_au AFTER UPDATE ON messages BEGIN
                    INSERT INTO message_fts(message_fts, rowid, content)
                    VALUES ('delete', old.id, old.content);
                    INSERT INTO message_fts(rowid, content)
                    VALUES (new.id, new.content);
                END;
                """
            )
            self._fts_messages = True
        except sqlite3.OperationalError:
            self._fts_messages = False

        try:
            self._connection.executescript(
                """
                CREATE VIRTUAL TABLE event_fts USING fts5(
                    summary,
                    event_type,
                    content='events',
                    content_rowid='id',
                    tokenize='unicode61'
                );

                CREATE TRIGGER events_ai AFTER INSERT ON events BEGIN
                    INSERT INTO event_fts(rowid, summary, event_type)
                    VALUES (new.id, new.summary, new.event_type);
                END;

                CREATE TRIGGER events_ad AFTER DELETE ON events BEGIN
                    INSERT INTO event_fts(event_fts, rowid, summary, event_type)
                    VALUES ('delete', old.id, old.summary, old.event_type);
                END;
                """
            )
            self._fts_events = True
        except sqlite3.OperationalError:
            self._fts_events = False

        try:
            self._connection.executescript(
                """
                CREATE VIRTUAL TABLE episode_fts USING fts5(
                    title,
                    summary,
                    content='episodes',
                    content_rowid='id',
                    tokenize='unicode61'
                );

                CREATE TRIGGER episodes_ai AFTER INSERT ON episodes BEGIN
                    INSERT INTO episode_fts(rowid, title, summary)
                    VALUES (new.id, new.title, new.summary);
                END;

                CREATE TRIGGER episodes_ad AFTER DELETE ON episodes BEGIN
                    INSERT INTO episode_fts(episode_fts, rowid, title, summary)
                    VALUES ('delete', old.id, old.title, old.summary);
                END;
                """
            )
            self._fts_episodes = True
        except sqlite3.OperationalError:
            self._fts_episodes = False

    def append(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Append a legacy chat_history-style message."""
        if not isinstance(item, dict):
            raise TypeError("A chat message must be a dictionary")
        role = str(item.get("role") or "assistant")
        content = str(item.get("content") or "")
        metadata = item.get("metadata")
        source = str(item.get("source") or "legacy_chat_history")
        visible = bool(item.get("visible", True))
        return self.append_message(
            role=role,
            content=content,
            source=source,
            visible=visible,
            metadata=metadata if isinstance(metadata, dict) else {},
            message_uid=item.get("message_uid") or item.get("id"),
            created_at=item.get("created_at"),
        )

    def append_message(
        self,
        role: str,
        content: str,
        *,
        source: str = "chat",
        visible: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
        message_uid: Optional[str] = None,
        created_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        role = str(role or "").strip().lower()
        if role not in self.VALID_ROLES:
            raise ValueError(f"Unsupported message role: {role}")
        if not isinstance(content, str):
            content = str(content)
        if not content.strip():
            raise ValueError("Message content cannot be empty")

        uid = str(message_uid or uuid.uuid4())
        timestamp = str(created_at or _utc_now())
        metadata_json = _json_dumps(metadata or {})

        with self._lock:
            self._ensure_open()
            cursor = self._connection.execute(
                """
                INSERT OR IGNORE INTO messages
                    (message_uid, session_id, role, content, source,
                     visible, created_at, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    uid,
                    self._session_id,
                    role,
                    content,
                    str(source or "chat"),
                    1 if visible else 0,
                    timestamp,
                    metadata_json,
                ),
            )
            self._connection.commit()
            row = self._connection.execute(
                "SELECT * FROM messages WHERE message_uid = ?",
                (uid,),
            ).fetchone()
            if row is None:
                raise RuntimeError("Message insert failed")
            return self._message_row(row)

    @staticmethod
    def _message_row(row: sqlite3.Row) -> Dict[str, Any]:
        result = dict(row)
        try:
            result["metadata"] = json.loads(result.pop("metadata_json") or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            result["metadata"] = {}
        result["visible"] = bool(result.get("visible", 0))
        return result

    def snapshot_messages(
        self,
        limit: Optional[int] = None,
        *,
        visible_only: bool = True,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            self._ensure_open()
            where = "session_id = ?"
            params: List[Any] = [self._session_id]
            if visible_only:
                where += " AND visible = 1"
            sql = f"SELECT * FROM messages WHERE {where} ORDER BY id"
            if limit is not None:
                safe_limit = max(0, int(limit))
                sql += " LIMIT ?"
                params.append(safe_limit)
                if safe_limit:
                    sql = f"SELECT * FROM (SELECT * FROM messages WHERE {where} ORDER BY id DESC LIMIT ?) ORDER BY id"
            rows = self._connection.execute(sql, params).fetchall()
            return [self._message_row(row) for row in rows]

    def message_window(
        self,
        message_uid: str,
        *,
        before: int = 2,
        after: int = 2,
    ) -> List[Dict[str, Any]]:
        """Return a small chronological window around a message in this session."""
        before = max(0, min(int(before), 10))
        after = max(0, min(int(after), 10))
        with self._lock:
            self._ensure_open()
            anchor = self._connection.execute(
                "SELECT id FROM messages WHERE session_id = ? AND message_uid = ?",
                (self._session_id, str(message_uid)),
            ).fetchone()
            if anchor is None:
                return []
            anchor_id = int(anchor["id"])
            rows = self._connection.execute(
                """
                SELECT * FROM messages
                WHERE session_id = ? AND id BETWEEN ? AND ?
                ORDER BY id
                """,
                (
                    self._session_id,
                    max(1, anchor_id - before),
                    anchor_id + after,
                ),
            ).fetchall()
            return [self._message_row(row) for row in rows]

    def _fts_match_expression(self, query: str) -> str:
        tokens = _safe_tokens(query)
        return " OR ".join('"' + token.replace('"', '""') + '"' for token in tokens)

    def search_messages(
        self,
        query: str,
        *,
        limit: int = 8,
        roles: Optional[Sequence[str]] = None,
        visible_only: bool = True,
    ) -> List[Dict[str, Any]]:
        tokens = _safe_tokens(query)
        if not tokens:
            return []
        limit = max(1, min(int(limit), 50))

        with self._lock:
            self._ensure_open()
            role_filter = ""
            params: List[Any] = [self._session_id]
            if visible_only:
                role_filter += " AND m.visible = 1"
            if roles:
                clean_roles = [str(role).lower() for role in roles if str(role).lower() in self.VALID_ROLES]
                if not clean_roles:
                    return []
                placeholders = ",".join("?" for _ in clean_roles)
                role_filter += f" AND m.role IN ({placeholders})"
                params.extend(clean_roles)

            rows = []
            if self._fts_messages:
                expression = self._fts_match_expression(query)
                if expression:
                    fts_params = list(params)
                    fts_params.append(expression)
                    fts_params.append(limit)
                    try:
                        rows = self._connection.execute(
                            f"""
                            SELECT m.*, bm25(message_fts) AS relevance
                            FROM message_fts
                            JOIN messages m ON m.id = message_fts.rowid
                            WHERE m.session_id = ?
                              AND message_fts MATCH ?
                              {role_filter}
                            ORDER BY relevance ASC, m.id DESC
                            LIMIT ?
                            """,
                            [self._session_id, expression] + params[1:] + [limit],
                        ).fetchall()
                    except sqlite3.OperationalError:
                        rows = []

            if not rows:
                like_clauses = " OR ".join("m.content LIKE ?" for _ in tokens)
                fallback_params: List[Any] = [self._session_id]
                fallback_sql = (
                    "SELECT m.* FROM messages m "
                    "WHERE m.session_id = ?"
                    + role_filter
                    + f" AND ({like_clauses}) ORDER BY m.id DESC LIMIT ?"
                )
                fallback_params.extend(params[1:])
                fallback_params.extend([f"%{token}%" for token in tokens])
                fallback_params.append(limit)
                rows = self._connection.execute(
                    fallback_sql,
                    fallback_params,
                ).fetchall()

            return [self._message_row(row) for row in rows]

    def append_event(
        self,
        event_type: str,
        summary: str,
        *,
        source: str = "application",
        payload: Optional[Dict[str, Any]] = None,
        related_message_uid: Optional[str] = None,
        event_uid: Optional[str] = None,
        created_at: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not str(event_type or "").strip():
            raise ValueError("event_type cannot be empty")
        if not str(summary or "").strip():
            raise ValueError("event summary cannot be empty")

        uid = str(event_uid or uuid.uuid4())
        with self._lock:
            self._ensure_open()
            self._connection.execute(
                """
                INSERT OR IGNORE INTO events
                    (event_uid, session_id, event_type, summary, source,
                     related_message_uid, created_at, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    uid,
                    self._session_id,
                    str(event_type),
                    str(summary),
                    str(source or "application"),
                    related_message_uid,
                    str(created_at or _utc_now()),
                    _json_dumps(payload or {}),
                ),
            )
            self._connection.commit()
            row = self._connection.execute(
                "SELECT * FROM events WHERE event_uid = ?",
                (uid,),
            ).fetchone()
            if row is None:
                raise RuntimeError("Event insert failed")
            result = dict(row)
            result["payload"] = json.loads(result.pop("payload_json") or "{}")
            return result

    def snapshot_events(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Return recent internal events from the active session."""
        with self._lock:
            self._ensure_open()
            sql = "SELECT * FROM events WHERE session_id = ? ORDER BY id"
            params: List[Any] = [self._session_id]
            if limit is not None:
                safe_limit = max(0, int(limit))
                sql = (
                    "SELECT * FROM (SELECT * FROM events "
                    "WHERE session_id = ? ORDER BY id DESC LIMIT ?) ORDER BY id"
                )
                params.append(safe_limit)
            rows = self._connection.execute(sql, params).fetchall()
            result = []
            for row in rows:
                item = dict(row)
                item["payload"] = json.loads(item.pop("payload_json") or "{}")
                result.append(item)
            return result

    def search_events(self, query: str, *, limit: int = 8) -> List[Dict[str, Any]]:
        tokens = _safe_tokens(query)
        if not tokens:
            return []
        limit = max(1, min(int(limit), 50))
        with self._lock:
            self._ensure_open()
            rows = []
            if self._fts_events:
                expression = self._fts_match_expression(query)
                try:
                    rows = self._connection.execute(
                        """
                        SELECT e.*, bm25(event_fts) AS relevance
                        FROM event_fts
                        JOIN events e ON e.id = event_fts.rowid
                        WHERE e.session_id = ? AND event_fts MATCH ?
                        ORDER BY relevance ASC, e.id DESC
                        LIMIT ?
                        """,
                        (self._session_id, expression, limit),
                    ).fetchall()
                except sqlite3.OperationalError:
                    rows = []
            if not rows:
                clauses = " OR ".join("(summary LIKE ? OR event_type LIKE ?)" for _ in tokens)
                params: List[Any] = [self._session_id]
                for token in tokens:
                    params.extend([f"%{token}%", f"%{token}%"])
                params.append(limit)
                rows = self._connection.execute(
                    f"SELECT * FROM events WHERE session_id = ? AND ({clauses}) ORDER BY id DESC LIMIT ?",
                    params,
                ).fetchall()

            result = []
            for row in rows:
                item = dict(row)
                item["payload"] = json.loads(item.pop("payload_json") or "{}")
                result.append(item)
            return result

    def append_episode(
        self,
        title: str,
        summary: str,
        *,
        source_message_uids: Optional[Iterable[str]] = None,
        tags: Optional[Iterable[str]] = None,
        started_at: Optional[str] = None,
        ended_at: Optional[str] = None,
        status: str = "open",
        episode_uid: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not str(title or "").strip() or not str(summary or "").strip():
            raise ValueError("Episode title and summary are required")
        uid = str(episode_uid or uuid.uuid4())
        sources = [str(value) for value in (source_message_uids or [])]
        clean_tags = [str(value) for value in (tags or [])]
        with self._lock:
            self._ensure_open()
            self._connection.execute(
                """
                INSERT OR IGNORE INTO episodes
                    (episode_uid, session_id, title, summary, started_at,
                     ended_at, status, source_message_uids_json, tags_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    uid,
                    self._session_id,
                    str(title),
                    str(summary),
                    started_at,
                    ended_at,
                    str(status or "open"),
                    _json_dumps(sources),
                    _json_dumps(clean_tags),
                    _utc_now(),
                ),
            )
            self._connection.commit()
            row = self._connection.execute(
                "SELECT * FROM episodes WHERE episode_uid = ?",
                (uid,),
            ).fetchone()
            if row is None:
                raise RuntimeError("Episode insert failed")
            item = dict(row)
            item["source_message_uids"] = json.loads(item.pop("source_message_uids_json") or "[]")
            item["tags"] = json.loads(item.pop("tags_json") or "[]")
            return item

    def search_episodes(self, query: str, *, limit: int = 8) -> List[Dict[str, Any]]:
        tokens = _safe_tokens(query)
        if not tokens:
            return []
        limit = max(1, min(int(limit), 50))
        with self._lock:
            self._ensure_open()
            rows = []
            if self._fts_episodes:
                expression = self._fts_match_expression(query)
                try:
                    rows = self._connection.execute(
                        """
                        SELECT e.*, bm25(episode_fts) AS relevance
                        FROM episode_fts
                        JOIN episodes e ON e.id = episode_fts.rowid
                        WHERE e.session_id = ? AND episode_fts MATCH ?
                        ORDER BY relevance ASC, e.id DESC
                        LIMIT ?
                        """,
                        (self._session_id, expression, limit),
                    ).fetchall()
                except sqlite3.OperationalError:
                    rows = []
            if not rows:
                clauses = " OR ".join("(title LIKE ? OR summary LIKE ?)" for _ in tokens)
                params: List[Any] = [self._session_id]
                for token in tokens:
                    params.extend([f"%{token}%", f"%{token}%"])
                params.append(limit)
                rows = self._connection.execute(
                    f"SELECT * FROM episodes WHERE session_id = ? AND ({clauses}) ORDER BY id DESC LIMIT ?",
                    params,
                ).fetchall()

            result = []
            for row in rows:
                item = dict(row)
                item["source_message_uids"] = json.loads(item.pop("source_message_uids_json") or "[]")
                item["tags"] = json.loads(item.pop("tags_json") or "[]")
                result.append(item)
            return result

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            self._ensure_open()
            values = {}
            for table in ("messages", "events", "episodes"):
                row = self._connection.execute(
                    f"SELECT COUNT(*) AS count FROM {table} WHERE session_id = ?",
                    (self._session_id,),
                ).fetchone()
                values[table] = int(row["count"])
            values["session_id"] = self._session_id
            values["fts_messages"] = self._fts_messages
            values["fts_events"] = self._fts_events
            values["fts_episodes"] = self._fts_episodes
            return values

    def clear(self) -> None:
        """Start a clean session and remove every record from the old session."""
        with self._lock:
            self._ensure_open()
            old_id = self._session_id
            for table in ("messages", "events", "episodes"):
                self._connection.execute(
                    f"DELETE FROM {table} WHERE session_id = ?",
                    (old_id,),
                )
            self._connection.commit()
            self._session_id = str(uuid.uuid4())

    def close(self) -> None:
        """Close the in-memory database. All session data disappears."""
        with self._lock:
            if self._closed:
                return
            self._connection.close()
            self._closed = True

    def __len__(self) -> int:
        with self._lock:
            self._ensure_open()
            row = self._connection.execute(
                "SELECT COUNT(*) AS count FROM messages WHERE session_id = ? AND visible = 1",
                (self._session_id,),
            ).fetchone()
            return int(row["count"])

    def __getitem__(self, index: SliceArg) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        messages = self.snapshot_messages()
        return messages[index]

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        return iter(self.snapshot_messages())

    def __bool__(self) -> bool:
        return len(self) > 0

    def __enter__(self) -> "SessionMemory":
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()
