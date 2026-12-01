"""Persistent, provider-agnostic store for V's personal experience.

Only explicitly submitted events and curated memories are written. There is no
automatic chat ingestion, platform-specific identity, or default database path.
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
import struct
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from memory_text import search_tokens

ENTITY_TYPES = frozenset({"person", "game", "place", "project", "organization", "object", "other"})
EVENT_SOURCES = frozenset({"user_report", "assistant_action", "environment_observation", "tool_result", "model_inference", "manual"})
MEMORY_TYPES = frozenset({"episode", "knowledge", "skill", "preference", "relationship", "task", "observation", "reflection"})
MEMORY_STATUSES = frozenset({"tentative", "active", "contested", "superseded", "retracted"})
MEMORY_RELATION_TYPES = frozenset({"supports", "contradicts", "superseded_by", "duplicate_of"})
MEMORY_RELATION_SOURCES = frozenset({"manual", "reviewer", "system"})
RELATIONSHIP_DIMENSIONS = frozenset({"familiarity", "trust", "respect", "sympathy", "irritation", "closeness"})
RELATIONSHIP_DEFAULTS = {"familiarity": 0.0, "trust": 0.5, "respect": 0.5, "sympathy": 0.5, "irritation": 0.0, "closeness": 0.0}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _clean(value: Any, limit: int = 4000) -> str:
    return " ".join(str(value or "").split()).strip()[:limit]


def _normalise_alias(value: Any) -> str:
    return " ".join(str(value or "").casefold().split()).strip()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _score(value: Any, field: str) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be a number in [0, 1]") from error
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f"{field} must be a finite number in [0, 1]")
    return score


def _tags(values: Optional[Iterable[Any]]) -> list[str]:
    result, seen = [], set()
    for raw in values or ():
        text = _clean(raw, 80)
        if text and text.casefold() not in seen:
            seen.add(text.casefold())
            result.append(text)
        if len(result) >= 32:
            break
    return result


class MemoryRevisionConflict(RuntimeError):
    """Raised when a memory changed after an editor loaded its current version."""


def _content_snapshot_from_row(row: Mapping[str, Any]) -> dict[str, Any]:
    raw_tags = row["tags_json"]
    try:
        tags = json.loads(raw_tags or "[]") if isinstance(raw_tags, str) else list(raw_tags or [])
    except (TypeError, ValueError, json.JSONDecodeError):
        tags = []
    return {
        "title": str(row["title"] or ""),
        "summary": str(row["summary"] or ""),
        "content": str(row["content"] or ""),
        "tags": _tags(tags),
    }


def _normalise_content_snapshot(values: Mapping[str, Any]) -> dict[str, Any]:
    title = _clean(values.get("title"), 240)
    summary = _clean(values.get("summary"), 1200)
    content = _clean(values.get("content"), 8000)
    if not title or not summary or not content:
        raise ValueError("title, summary and content are required")
    raw_tags = values.get("tags", values.get("tags_json", ()))
    if isinstance(raw_tags, str):
        try:
            parsed = json.loads(raw_tags)
            raw_tags = parsed if isinstance(parsed, list) else [raw_tags]
        except (TypeError, ValueError, json.JSONDecodeError):
            raw_tags = [part.strip() for part in raw_tags.split(",")]
    return {"title": title, "summary": summary, "content": content, "tags": _tags(raw_tags)}


class PersonalMemoryStore:
    """SQLite personal-memory backend; callers must opt in with an explicit path.

    Use ":memory:" for tests. A filesystem path persists across process restarts.
    Experience events and content revision history are append-only. Manual
    content changes and status changes have separate audit trails.
    """

    def __init__(self, database_path: str | Path, *, timeout: float = 5.0) -> None:
        path = str(database_path)
        if not path:
            raise ValueError("database_path must be explicit")
        if path != ":memory:":
            target = Path(path).expanduser()
            target.parent.mkdir(parents=True, exist_ok=True)
            path = str(target)
        self.database_path = path
        self._lock = threading.RLock()
        self._closed = False
        self._db = sqlite3.connect(path, timeout=max(.1, float(timeout)),
                                   check_same_thread=False, isolation_level="DEFERRED")
        try:
            self._db.row_factory = sqlite3.Row
            self._db.execute("PRAGMA foreign_keys=ON")
            if path != ":memory:":
                self._db.execute("PRAGMA journal_mode=WAL")
            self._fts_available = False
            self._schema()
        except Exception:
            # SQLite may have opened a handle before schema validation fails
            # (for example, when an existing database file is corrupted).
            # Always release it: Windows cannot remove the test/temp file while
            # this partially initialized connection remains open.
            try:
                self._db.close()
            finally:
                self._closed = True
            raise

    @property
    def fts_available(self) -> bool:
        return self._fts_available

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("PersonalMemoryStore is closed")

    def _schema(self) -> None:
        with self._lock:
            self._ensure_open()
            self._db.executescript("""
                CREATE TABLE IF NOT EXISTS entities(
                    entity_id TEXT PRIMARY KEY, entity_type TEXT NOT NULL,
                    canonical_name TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS entity_aliases(
                    alias_id TEXT PRIMARY KEY, entity_id TEXT NOT NULL REFERENCES entities(entity_id),
                    alias TEXT NOT NULL, normalized_alias TEXT NOT NULL,
                    namespace TEXT NOT NULL DEFAULT '', source TEXT NOT NULL DEFAULT 'observed',
                    confidence REAL NOT NULL, created_at TEXT NOT NULL,
                    UNIQUE(entity_id, normalized_alias, namespace));
                CREATE INDEX IF NOT EXISTS idx_alias_lookup ON entity_aliases(normalized_alias, namespace);
                CREATE TABLE IF NOT EXISTS experience_events(
                    event_id TEXT PRIMARY KEY, event_type TEXT NOT NULL, summary TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}', source_type TEXT NOT NULL,
                    source_ref TEXT NOT NULL DEFAULT '', confidence REAL NOT NULL,
                    observed_at TEXT NOT NULL, recorded_at TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS idx_event_time ON experience_events(observed_at);
                CREATE TABLE IF NOT EXISTS external_event_receipts(
                    source_event_id TEXT PRIMARY KEY,
                    experience_event_id TEXT REFERENCES experience_events(event_id),
                    source_ref TEXT NOT NULL DEFAULT '',
                    disposition TEXT NOT NULL,
                    processed_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS event_entities(
                    event_id TEXT NOT NULL REFERENCES experience_events(event_id),
                    entity_id TEXT NOT NULL REFERENCES entities(entity_id), role TEXT NOT NULL,
                    PRIMARY KEY(event_id, entity_id, role));
                CREATE TABLE IF NOT EXISTS personal_memories(
                    memory_id TEXT PRIMARY KEY, memory_type TEXT NOT NULL, title TEXT NOT NULL,
                    summary TEXT NOT NULL, content TEXT NOT NULL, source_type TEXT NOT NULL,
                    source_ref TEXT NOT NULL DEFAULT '', confidence REAL NOT NULL,
                    significance REAL NOT NULL, status TEXT NOT NULL, occurred_at TEXT NOT NULL,
                    recorded_at TEXT NOT NULL, tags_json TEXT NOT NULL DEFAULT '[]',
                    metadata_json TEXT NOT NULL DEFAULT '{}');
                CREATE INDEX IF NOT EXISTS idx_memory_status_time ON personal_memories(status, occurred_at DESC);
                CREATE TABLE IF NOT EXISTS personal_memory_embeddings(
                    memory_id TEXT NOT NULL REFERENCES personal_memories(memory_id) ON DELETE CASCADE,
                    model_id TEXT NOT NULL, text_hash TEXT NOT NULL,
                    dimensions INTEGER NOT NULL, vector_blob BLOB NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY(memory_id, model_id));
                CREATE INDEX IF NOT EXISTS idx_memory_embeddings_model ON personal_memory_embeddings(model_id, memory_id);
                CREATE TABLE IF NOT EXISTS memory_entities(
                    memory_id TEXT NOT NULL REFERENCES personal_memories(memory_id),
                    entity_id TEXT NOT NULL REFERENCES entities(entity_id), role TEXT NOT NULL,
                    PRIMARY KEY(memory_id, entity_id, role));
                CREATE TABLE IF NOT EXISTS memory_source_events(
                    memory_id TEXT NOT NULL REFERENCES personal_memories(memory_id),
                    event_id TEXT NOT NULL REFERENCES experience_events(event_id), role TEXT NOT NULL,
                    PRIMARY KEY(memory_id, event_id, role));
                CREATE TABLE IF NOT EXISTS memory_status_history(
                    history_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    memory_id TEXT NOT NULL REFERENCES personal_memories(memory_id),
                    old_status TEXT, new_status TEXT NOT NULL, reason TEXT NOT NULL,
                    changed_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS memory_content_revisions(
                    revision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    memory_id TEXT NOT NULL REFERENCES personal_memories(memory_id),
                    revision_type TEXT NOT NULL, source TEXT NOT NULL,
                    reason TEXT NOT NULL, old_values_json TEXT NOT NULL,
                    new_values_json TEXT NOT NULL, changed_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS memory_relations(
                    relation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    from_memory_id TEXT NOT NULL REFERENCES personal_memories(memory_id),
                    to_memory_id TEXT NOT NULL REFERENCES personal_memories(memory_id),
                    relation_type TEXT NOT NULL,
                    source TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(from_memory_id, to_memory_id, relation_type),
                    CHECK(from_memory_id <> to_memory_id));
                CREATE INDEX IF NOT EXISTS idx_memory_relations_from
                    ON memory_relations(from_memory_id, status);
                CREATE INDEX IF NOT EXISTS idx_memory_relations_to
                    ON memory_relations(to_memory_id, status);
                CREATE TABLE IF NOT EXISTS memory_relation_history(
                    history_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    relation_id INTEGER NOT NULL REFERENCES memory_relations(relation_id),
                    old_status TEXT,
                    new_status TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    changed_at TEXT NOT NULL);
                CREATE TRIGGER IF NOT EXISTS memory_relation_history_no_update
                BEFORE UPDATE ON memory_relation_history BEGIN
                    SELECT RAISE(ABORT, 'memory relation history is append-only');
                END;
                CREATE TRIGGER IF NOT EXISTS memory_relation_history_no_delete
                BEFORE DELETE ON memory_relation_history BEGIN
                    SELECT RAISE(ABORT, 'memory relation history is append-only');
                END;
                CREATE INDEX IF NOT EXISTS idx_memory_content_revisions
                    ON memory_content_revisions(memory_id, revision_id);
                CREATE TRIGGER IF NOT EXISTS memory_content_revisions_no_update
                BEFORE UPDATE ON memory_content_revisions BEGIN
                    SELECT RAISE(ABORT, 'memory content revisions are append-only');
                END;
                CREATE TRIGGER IF NOT EXISTS memory_content_revisions_no_delete
                BEFORE DELETE ON memory_content_revisions BEGIN
                    SELECT RAISE(ABORT, 'memory content revisions are append-only');
                END;
                CREATE TABLE IF NOT EXISTS relationship_dimensions(
                    entity_id TEXT NOT NULL REFERENCES entities(entity_id),
                    dimension TEXT NOT NULL, value REAL NOT NULL, confidence REAL NOT NULL,
                    evidence_count INTEGER NOT NULL, updated_at TEXT NOT NULL,
                    PRIMARY KEY(entity_id, dimension));
                CREATE TABLE IF NOT EXISTS relationship_evidence(
                    evidence_id TEXT PRIMARY KEY, entity_id TEXT NOT NULL REFERENCES entities(entity_id),
                    dimension TEXT NOT NULL, delta REAL NOT NULL, confidence REAL NOT NULL,
                    source_event_id TEXT NOT NULL REFERENCES experience_events(event_id),
                    rationale TEXT NOT NULL, old_value REAL NOT NULL, new_value REAL NOT NULL,
                    recorded_at TEXT NOT NULL,
                    UNIQUE(entity_id, dimension, source_event_id));
                CREATE TABLE IF NOT EXISTS entity_identity_history(
                    history_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    entity_id TEXT NOT NULL REFERENCES entities(entity_id),
                    old_canonical_name TEXT NOT NULL, new_canonical_name TEXT NOT NULL,
                    confirmation_source TEXT NOT NULL, source_ref TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL, aliases_json TEXT NOT NULL DEFAULT '[]',
                    changed_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS pending_identity_confirmations(
                    pending_id TEXT PRIMARY KEY,
                    entity_id TEXT NOT NULL REFERENCES entities(entity_id),
                    observed_alias TEXT NOT NULL, normalized_alias TEXT NOT NULL,
                    namespace TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                    resolved_at TEXT, source_ref TEXT NOT NULL DEFAULT '',
                    UNIQUE(entity_id, normalized_alias, namespace));
            """)
            pending_columns = {
                row["name"] for row in self._db.execute(
                    "PRAGMA table_info(pending_identity_confirmations)"
                ).fetchall()
            }
            if "question_asked_at" not in pending_columns:
                self._db.execute(
                    "ALTER TABLE pending_identity_confirmations ADD COLUMN question_asked_at TEXT"
                )
                self._db.commit()
            try:
                self._db.executescript("""
                    CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
                        memory_id UNINDEXED, title, summary, content, tags, tokenize='unicode61');
                    CREATE TRIGGER IF NOT EXISTS memories_fts_ai AFTER INSERT ON personal_memories BEGIN
                        INSERT INTO memory_fts(memory_id,title,summary,content,tags)
                        VALUES(new.memory_id,new.title,new.summary,new.content,new.tags_json);
                    END;
                    CREATE TRIGGER IF NOT EXISTS memories_fts_au
                    AFTER UPDATE OF title,summary,content,tags_json ON personal_memories BEGIN
                        DELETE FROM memory_fts WHERE memory_id=old.memory_id;
                        INSERT INTO memory_fts(memory_id,title,summary,content,tags)
                        VALUES(new.memory_id,new.title,new.summary,new.content,new.tags_json);
                    END;
                """)
                self._fts_available = True
            except sqlite3.OperationalError:
                self._fts_available = False

            # Existing databases predate content revision history. Capture a
            # one-time baseline for each record without changing its contents.
            rows_without_history = self._db.execute(
                """SELECT m.* FROM personal_memories m
                   WHERE NOT EXISTS(
                       SELECT 1 FROM memory_content_revisions h WHERE h.memory_id=m.memory_id
                   )"""
            ).fetchall()
            for memory_row in rows_without_history:
                snapshot = _content_snapshot_from_row(memory_row)
                self._db.execute(
                    """INSERT INTO memory_content_revisions(
                           memory_id,revision_type,source,reason,old_values_json,new_values_json,changed_at
                       ) VALUES(?, 'baseline', 'migration',
                                'Initial snapshot captured when content revision history was added',
                                '{}', ?, ?)""",
                    (memory_row["memory_id"], _json(snapshot), memory_row["recorded_at"]),
                )
            self._db.commit()

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._db.close()
                self._closed = True

    def __enter__(self) -> "PersonalMemoryStore":
        self._ensure_open()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def _insert_alias(self, entity_id: str, alias: Any, namespace: str,
                      source: str, confidence: float) -> None:
        label = _clean(alias, 240)
        normalized = _normalise_alias(label)
        if not normalized:
            return
        self._db.execute(
            """INSERT OR IGNORE INTO entity_aliases
               (alias_id,entity_id,alias,normalized_alias,namespace,source,confidence,created_at)
               VALUES(?,?,?,?,?,?,?,?)""",
            (uuid.uuid4().hex, entity_id, label, normalized,
             _clean(namespace, 120).casefold(), _clean(source, 80) or "observed",
             confidence, _utc_now()),
        )

    def register_entity(self, entity_type: str, canonical_name: str, *,
                        aliases: Optional[Iterable[str]] = None, description: str = "",
                        metadata: Optional[Mapping[str, Any]] = None, entity_id: Optional[str] = None,
                        namespace: str = "", alias_source: str = "manual",
                        confidence: float = 1.0) -> dict[str, Any]:
        kind, name = str(entity_type or "").strip().casefold(), _clean(canonical_name, 240)
        if kind not in ENTITY_TYPES:
            raise ValueError(f"Unsupported entity type: {entity_type}")
        if not name:
            raise ValueError("canonical_name cannot be empty")
        score, uid, now = _score(confidence, "confidence"), str(entity_id or uuid.uuid4().hex), _utc_now()
        with self._lock:
            self._ensure_open()
            try:
                self._db.execute(
                    "INSERT INTO entities VALUES(?,?,?,?,?,?,?)",
                    (uid, kind, name, _clean(description), _json(dict(metadata or {})), now, now))
                self._insert_alias(uid, name, namespace, alias_source, score)
                for alias in aliases or ():
                    self._insert_alias(uid, alias, namespace, alias_source, score)
                self._db.commit()
            except Exception:
                self._db.rollback()
                raise
        return self.get_entity(uid)  # type: ignore[return-value]

    def add_entity_alias(self, entity_id: str, alias: str, *, namespace: str = "",
                         source: str = "observed", confidence: float = 1.0) -> bool:
        score = _score(confidence, "confidence")
        with self._lock:
            self._ensure_open()
            try:
                if not self._db.execute("SELECT 1 FROM entities WHERE entity_id=?", (entity_id,)).fetchone():
                    raise KeyError(f"Unknown entity: {entity_id}")
                before = self._db.total_changes
                self._insert_alias(str(entity_id), alias, namespace, source, score)
                inserted = self._db.total_changes > before
                self._db.commit()
                return inserted
            except Exception:
                self._db.rollback()
                raise

    def get_entity(self, entity_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            self._ensure_open()
            row = self._db.execute("SELECT * FROM entities WHERE entity_id=?", (str(entity_id),)).fetchone()
            if row is None:
                return None
            aliases = self._db.execute(
                """SELECT alias,namespace,source,confidence,created_at FROM entity_aliases
                   WHERE entity_id=? ORDER BY created_at,alias""", (str(entity_id),)).fetchall()
            return {"entity_id": row["entity_id"], "entity_type": row["entity_type"],
                    "canonical_name": row["canonical_name"], "description": row["description"],
                    "metadata": json.loads(row["metadata_json"] or "{}"),
                    "aliases": [dict(item) for item in aliases],
                    "created_at": row["created_at"], "updated_at": row["updated_at"]}

    def resolve_entity_alias(self, alias: str, *, namespace: Optional[str] = None) -> dict[str, Any]:
        label, normalized = _clean(alias, 240), _normalise_alias(alias)
        if not normalized:
            return {"status": "unknown", "query": label, "candidates": []}
        with self._lock:
            self._ensure_open()
            params: list[Any] = [normalized]
            scope = ""
            if namespace is not None:
                scope = " AND a.namespace IN ('', ?)"
                params.append(_clean(namespace, 120).casefold())
            rows = self._db.execute(
                """SELECT e.*,a.alias AS matched_alias,a.namespace AS matched_namespace,
                          a.source AS alias_source,a.confidence AS alias_confidence
                   FROM entity_aliases a JOIN entities e USING(entity_id)
                   WHERE a.normalized_alias=?""" + scope +
                " ORDER BY a.confidence DESC,e.canonical_name COLLATE NOCASE", params).fetchall()
        found: dict[str, dict[str, Any]] = {}
        for row in rows:
            candidate = {"entity_id": row["entity_id"], "entity_type": row["entity_type"],
                         "canonical_name": row["canonical_name"],
                         "metadata": json.loads(row["metadata_json"] or "{}"),
                         "matched_alias": row["matched_alias"],
                         "namespace": row["matched_namespace"], "alias_source": row["alias_source"],
                         "confidence": float(row["alias_confidence"])}
            current = found.get(candidate["entity_id"])
            if current is None or candidate["confidence"] > current["confidence"]:
                found[candidate["entity_id"]] = candidate
        candidates = sorted(found.values(), key=lambda x: (-x["confidence"], x["canonical_name"].casefold()))
        status = "unknown" if not candidates else "matched" if len(candidates) == 1 else "ambiguous"
        return {"status": status, "query": label, "candidates": candidates}

    def find_entity_mentions_in_text(self, text: str, *, namespace: Optional[str] = None,
                                     limit: int = 20) -> list[dict[str, Any]]:
        source_text = str(text or "")
        if not source_text.strip():
            return []
        with self._lock:
            self._ensure_open()
            params: tuple[Any, ...] = ()
            scope = ""
            if namespace is not None:
                scope = " WHERE namespace IN ('', ?)"
                params = (_clean(namespace, 120).casefold(),)
            rows = self._db.execute(
                """SELECT normalized_alias,MIN(alias) AS alias FROM entity_aliases""" + scope +
                " GROUP BY normalized_alias ORDER BY LENGTH(normalized_alias) DESC", params).fetchall()
        found = []
        for row in rows:
            alias, normalized = str(row["alias"]), str(row["normalized_alias"])
            if len(normalized) < 2:
                continue
            pattern = r"(?<!\w)" + r"\s+".join(re.escape(w) for w in normalized.split()) + r"(?!\w)"
            match = re.search(pattern, source_text, flags=re.IGNORECASE | re.UNICODE)
            if match:
                found.append((match.start(), match.end(), alias))
        selected: list[tuple[int, int, str]] = []
        for item in sorted(found, key=lambda x: (-(x[1] - x[0]), x[0])):
            start, end, _ = item
            if any(start < prev_end and end > prev_start for prev_start, prev_end, _ in selected):
                continue
            selected.append(item)
            if len(selected) >= max(1, min(int(limit), 50)):
                break
        selected.sort(key=lambda x: x[0])
        return [self.resolve_entity_alias(alias, namespace=namespace) for _, _, alias in selected]

    @staticmethod
    def _normalise_entity_links(entities: Optional[Iterable[str | Mapping[str, str]]]) -> list[tuple[str, str]]:
        result, seen = [], set()
        for item in entities or ():
            if isinstance(item, Mapping):
                uid, role = str(item.get("entity_id") or "").strip(), _clean(item.get("role") or "related", 80)
            else:
                uid, role = str(item or "").strip(), "related"
            if uid and (uid, role) not in seen:
                seen.add((uid, role))
                result.append((uid, role))
        return result

    def _validate_entity_links(self, links: Sequence[tuple[str, str]]) -> None:
        for uid, _ in links:
            if not self._db.execute("SELECT 1 FROM entities WHERE entity_id=?", (uid,)).fetchone():
                raise KeyError(f"Unknown entity: {uid}")

    def _event_links(self, event_id: str) -> list[dict[str, str]]:
        rows = self._db.execute("SELECT entity_id,role FROM event_entities WHERE event_id=? ORDER BY entity_id,role",
                                (event_id,)).fetchall()
        return [dict(row) for row in rows]

    def _event_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        return {"event_id": row["event_id"], "event_type": row["event_type"],
                "summary": row["summary"], "details": json.loads(row["details_json"] or "{}"),
                "source_type": row["source_type"], "source_ref": row["source_ref"],
                "confidence": float(row["confidence"]), "observed_at": row["observed_at"],
                "recorded_at": row["recorded_at"], "entities": self._event_links(row["event_id"])}

    def get_processed_external_event_ids(self, source_event_ids: Iterable[str]) -> set[str]:
        ids = list(dict.fromkeys(
            _clean(item, 180) for item in (source_event_ids or ()) if _clean(item, 180)
        ))
        if not ids:
            return set()
        found = set()
        with self._lock:
            self._ensure_open()
            for offset in range(0, len(ids), 400):
                batch = ids[offset:offset + 400]
                rows = self._db.execute(
                    "SELECT source_event_id FROM external_event_receipts WHERE source_event_id IN (" +
                    ",".join("?" for _ in batch) + ")",
                    batch,
                ).fetchall()
                found.update(str(row["source_event_id"]) for row in rows)
        return found

    def mark_external_event_ids_processed(
        self, source_event_ids: Iterable[str], *,
        disposition: str = "rejected", source_ref: str = "",
        experience_event_id: Optional[str] = None,
    ) -> int:
        """Record that V reviewed source events even when she chose not to retain them.

        These receipts contain identifiers only, not the rejected event content.
        They prevent the same game outcome from repeatedly invoking the reviewer.
        """
        ids = list(dict.fromkeys(
            _clean(item, 180) for item in (source_event_ids or ()) if _clean(item, 180)
        ))
        state = _clean(disposition, 40).casefold() or "reviewed"
        if not ids:
            return 0
        now, source = _utc_now(), _clean(source_ref, 240)
        linked_event_id = str(experience_event_id or "").strip() or None
        with self._lock:
            self._ensure_open()
            try:
                if linked_event_id and not self._db.execute(
                    "SELECT 1 FROM experience_events WHERE event_id=?", (linked_event_id,)
                ).fetchone():
                    raise KeyError(f"Unknown experience event: {linked_event_id}")
                before = self._db.total_changes
                self._db.executemany(
                    """INSERT OR IGNORE INTO external_event_receipts
                       (source_event_id,experience_event_id,source_ref,disposition,processed_at)
                       VALUES(?,?,?,?,?)""",
                    [(item, linked_event_id, source, state, now) for item in ids],
                )
                self._db.commit()
                return self._db.total_changes - before
            except Exception:
                self._db.rollback()
                raise

    def list_external_event_receipts(self, *, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            self._ensure_open()
            rows = self._db.execute(
                """SELECT source_event_id,experience_event_id,source_ref,disposition,processed_at
                   FROM external_event_receipts ORDER BY processed_at DESC LIMIT ?""",
                (max(1, min(int(limit), 500)),),
            ).fetchall()
            return [dict(row) for row in rows]

    def record_event(self, event_type: str, summary: str, *, details: Optional[Mapping[str, Any]] = None,
                     source_type: str, source_ref: str = "", confidence: float = 1.0,
                     observed_at: Optional[str] = None, event_id: Optional[str] = None,
                     entities: Optional[Iterable[str | Mapping[str, str]]] = None,
                     register_external_receipts: bool = True) -> dict[str, Any]:
        kind, text, source = _clean(event_type, 100).casefold(), _clean(summary, 2000), str(source_type or "").strip().casefold()
        if not kind or not text:
            raise ValueError("event_type and summary are required")
        if source not in EVENT_SOURCES:
            raise ValueError(f"Unsupported event source: {source_type}")
        score, uid = _score(confidence, "confidence"), str(event_id or uuid.uuid4().hex)
        links, observed, recorded = self._normalise_entity_links(entities), _clean(observed_at, 80) or _utc_now(), _utc_now()
        with self._lock:
            self._ensure_open()
            try:
                existing = self._db.execute("SELECT * FROM experience_events WHERE event_id=?", (uid,)).fetchone()
                if existing is not None:
                    self._db.rollback()
                    return self._event_dict(existing)
                self._validate_entity_links(links)
                self._db.execute("INSERT INTO experience_events VALUES(?,?,?,?,?,?,?,?,?)",
                                 (uid, kind, text, _json(dict(details or {})), source, _clean(source_ref, 240),
                                  score, observed, recorded))
                self._db.executemany("INSERT INTO event_entities VALUES(?,?,?)",
                                     [(uid, eid, role) for eid, role in links])
                external_ids = details.get("source_event_ids", ()) if isinstance(details, Mapping) else ()
                if register_external_receipts and isinstance(external_ids, (list, tuple, set)):
                    normalized_external_ids = list(dict.fromkeys(
                        _clean(item, 180) for item in external_ids if _clean(item, 180)
                    ))
                    self._db.executemany(
                        """INSERT OR IGNORE INTO external_event_receipts
                           (source_event_id,experience_event_id,source_ref,disposition,processed_at)
                           VALUES(?,?,?,?,?)""",
                        [(item, uid, _clean(source_ref, 240), "recorded", recorded)
                         for item in normalized_external_ids],
                    )
                self._db.commit()
            except Exception:
                self._db.rollback()
                raise
        return self.get_event(uid)  # type: ignore[return-value]

    def get_event(self, event_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            self._ensure_open()
            row = self._db.execute("SELECT * FROM experience_events WHERE event_id=?", (str(event_id),)).fetchone()
            return self._event_dict(row) if row else None

    def list_events(self, *, entity_ids: Optional[Iterable[str]] = None,
                    event_types: Optional[Iterable[str]] = None, limit: int = 100) -> list[dict[str, Any]]:
        entities = list(dict.fromkeys(str(x) for x in (entity_ids or ()) if str(x)))
        types = [str(x).strip().casefold() for x in (event_types or ()) if str(x).strip()]
        clauses, params, join = [], [], ""
        if types:
            clauses.append("e.event_type IN (" + ",".join("?" for _ in types) + ")")
            params.extend(types)
        if entities:
            join = " JOIN event_entities ee ON ee.event_id=e.event_id"
            clauses.append("ee.entity_id IN (" + ",".join("?" for _ in entities) + ")")
            params.extend(entities)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with self._lock:
            self._ensure_open()
            rows = self._db.execute("SELECT DISTINCT e.* FROM experience_events e" + join + where +
                                    " ORDER BY e.observed_at DESC,e.recorded_at DESC LIMIT ?",
                                    params + [max(1, min(int(limit), 500))]).fetchall()
            return [self._event_dict(row) for row in rows]

    def _validate_event_sources(self, event_ids: Sequence[str]) -> None:
        for uid in event_ids:
            if not self._db.execute("SELECT 1 FROM experience_events WHERE event_id=?", (uid,)).fetchone():
                raise KeyError(f"Unknown source event: {uid}")

    def _memory_links(self, memory_id: str) -> list[dict[str, str]]:
        rows = self._db.execute("SELECT entity_id,role FROM memory_entities WHERE memory_id=? ORDER BY entity_id,role",
                                (memory_id,)).fetchall()
        return [dict(row) for row in rows]

    def _memory_sources(self, memory_id: str) -> list[str]:
        rows = self._db.execute("SELECT event_id FROM memory_source_events WHERE memory_id=? ORDER BY event_id",
                                (memory_id,)).fetchall()
        return [str(row["event_id"]) for row in rows]

    def _memory_relation_links(self, memory_id: str, *, limit: int = 8) -> list[dict[str, Any]]:
        rows = self._db.execute(
            """SELECT r.relation_id,r.relation_type,r.status,r.source,r.reason,r.created_at,
                      CASE WHEN r.from_memory_id=? THEN 'outgoing' ELSE 'incoming' END AS direction,
                      CASE WHEN r.from_memory_id=? THEN target.memory_id ELSE source.memory_id END AS related_memory_id,
                      CASE WHEN r.from_memory_id=? THEN target.title ELSE source.title END AS related_title
               FROM memory_relations r
               JOIN personal_memories source ON source.memory_id=r.from_memory_id
               JOIN personal_memories target ON target.memory_id=r.to_memory_id
               WHERE r.status='active' AND (r.from_memory_id=? OR r.to_memory_id=?)
               ORDER BY r.created_at,r.relation_id LIMIT ?""",
            (memory_id, memory_id, memory_id, memory_id, memory_id,
             max(1, min(int(limit), 24))),
        ).fetchall()
        return [dict(row) for row in rows]

    def _memory_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        return {"memory_id": row["memory_id"], "memory_type": row["memory_type"], "title": row["title"],
                "summary": row["summary"], "content": row["content"], "source_type": row["source_type"],
                "source_ref": row["source_ref"], "confidence": float(row["confidence"]),
                "significance": float(row["significance"]), "status": row["status"],
                "occurred_at": row["occurred_at"], "recorded_at": row["recorded_at"],
                "tags": json.loads(row["tags_json"] or "[]"), "metadata": json.loads(row["metadata_json"] or "{}"),
                "entities": self._memory_links(row["memory_id"]),
                "source_event_ids": self._memory_sources(row["memory_id"]),
                "relations": self._memory_relation_links(row["memory_id"])}

    def create_memory(self, memory_type: str, title: str, summary: str, content: str, *,
                      source_type: str, source_ref: str = "", confidence: float = 1.0,
                      significance: float = .5, status: str = "tentative",
                      occurred_at: Optional[str] = None, tags: Optional[Iterable[str]] = None,
                      metadata: Optional[Mapping[str, Any]] = None,
                      entities: Optional[Iterable[str | Mapping[str, str]]] = None,
                      source_event_ids: Optional[Iterable[str]] = None,
                      memory_id: Optional[str] = None) -> dict[str, Any]:
        kind, source, state = (str(memory_type or "").strip().casefold(),
                               str(source_type or "").strip().casefold(),
                               str(status or "").strip().casefold())
        title_text, summary_text, content_text = _clean(title, 240), _clean(summary, 1200), _clean(content, 8000)
        if kind not in MEMORY_TYPES or source not in EVENT_SOURCES or state not in MEMORY_STATUSES:
            raise ValueError("Unsupported memory type, source, or status")
        if not title_text or not summary_text or not content_text:
            raise ValueError("title, summary and content are required")
        conf, sig = _score(confidence, "confidence"), _score(significance, "significance")
        occurred, recorded, uid = _clean(occurred_at, 80) or _utc_now(), _utc_now(), str(memory_id or uuid.uuid4().hex)
        links = self._normalise_entity_links(entities)
        sources = list(dict.fromkeys(str(x).strip() for x in (source_event_ids or ()) if str(x).strip()))
        memory_tags = _tags(tags)
        with self._lock:
            self._ensure_open()
            try:
                self._validate_entity_links(links)
                self._validate_event_sources(sources)
                self._db.execute("INSERT INTO personal_memories VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                 (uid, kind, title_text, summary_text, content_text, source,
                                  _clean(source_ref, 240), conf, sig, state, occurred, recorded,
                                  _json(memory_tags), _json(dict(metadata or {}))))
                self._db.executemany("INSERT INTO memory_entities VALUES(?,?,?)",
                                     [(uid, eid, role) for eid, role in links])
                self._db.executemany("INSERT INTO memory_source_events VALUES(?,?,'evidence')",
                                     [(uid, event) for event in sources])
                self._db.execute("INSERT INTO memory_status_history(memory_id,old_status,new_status,reason,changed_at) VALUES(?,NULL,?,'created',?)",
                                 (uid, state, recorded))
                self._db.execute(
                    """INSERT INTO memory_content_revisions(
                           memory_id,revision_type,source,reason,old_values_json,new_values_json,changed_at
                       ) VALUES(?, 'created', 'system', 'Initial memory content', '{}', ?, ?)""",
                    (uid, _json({"title": title_text, "summary": summary_text,
                                 "content": content_text, "tags": memory_tags}), recorded),
                )
                self._db.commit()
            except Exception:
                self._db.rollback()
                raise
        return self.get_memory(uid)  # type: ignore[return-value]

    def get_memory_content_history(self, memory_id: str) -> list[dict[str, Any]]:
        """Return immutable content snapshots in chronological order."""
        with self._lock:
            self._ensure_open()
            rows = self._db.execute(
                """SELECT revision_id,memory_id,revision_type,source,reason,
                          old_values_json,new_values_json,changed_at
                   FROM memory_content_revisions
                   WHERE memory_id=? ORDER BY revision_id""",
                (str(memory_id),),
            ).fetchall()
            result = []
            for row in rows:
                item = dict(row)
                try:
                    item["old_values"] = json.loads(item.pop("old_values_json") or "{}")
                except (TypeError, ValueError, json.JSONDecodeError):
                    item["old_values"] = {}
                try:
                    item["new_values"] = json.loads(item.pop("new_values_json") or "{}")
                except (TypeError, ValueError, json.JSONDecodeError):
                    item["new_values"] = {}
                result.append(item)
            return result

    def update_memory_content(
        self, memory_id: str, *, title: str, summary: str, content: str,
        tags: Optional[Iterable[str]] = None, reason: str,
        expected_current: Optional[Mapping[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        """Edit user-curated text while preserving provenance and an audit trail.

        expected_current is the content snapshot seen when the editor opened.
        It prevents a stale editor from silently overwriting a newer revision.
        """
        reason_text = _clean(reason, 500)
        if not reason_text:
            raise ValueError("A reason is required for a manual memory edit")
        new_title = _clean(title, 240)
        new_summary = _clean(summary, 1200)
        new_content = _clean(content, 8000)
        if not new_title or not new_summary or not new_content:
            raise ValueError("title, summary and content are required")

        with self._lock:
            self._ensure_open()
            try:
                self._db.execute("BEGIN IMMEDIATE")
                row = self._db.execute(
                    "SELECT * FROM personal_memories WHERE memory_id=?", (str(memory_id),)
                ).fetchone()
                if row is None:
                    self._db.rollback()
                    return None
                old_values = _content_snapshot_from_row(row)
                if expected_current is not None:
                    expected = _normalise_content_snapshot(expected_current)
                    if expected != old_values:
                        raise MemoryRevisionConflict(
                            "This memory changed after the editor was opened. Reload it before saving."
                        )
                new_values = {
                    "title": new_title,
                    "summary": new_summary,
                    "content": new_content,
                    "tags": old_values["tags"] if tags is None else _tags(tags),
                }
                if new_values == old_values:
                    self._db.commit()
                    return self._memory_dict(row)

                changed_at = _utc_now()
                self._db.execute(
                    """UPDATE personal_memories
                       SET title=?,summary=?,content=?,tags_json=?
                       WHERE memory_id=?""",
                    (new_values["title"], new_values["summary"], new_values["content"],
                     _json(new_values["tags"]), str(memory_id)),
                )
                self._db.execute(
                    "DELETE FROM personal_memory_embeddings WHERE memory_id=?",
                    (str(memory_id),),
                )
                self._db.execute(
                    """INSERT INTO memory_content_revisions(
                           memory_id,revision_type,source,reason,old_values_json,new_values_json,changed_at
                       ) VALUES(?, 'edit', 'manual', ?, ?, ?, ?)""",
                    (str(memory_id), reason_text, _json(old_values), _json(new_values), changed_at),
                )
                self._db.commit()
            except Exception:
                self._db.rollback()
                raise
        return self.get_memory(str(memory_id))

    def revert_memory_revision(
        self, memory_id: str, revision_id: int, *, reason: str,
        expected_current: Optional[Mapping[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        """Restore an earlier snapshot as a new revision; never erase history."""
        reason_text = _clean(reason, 500)
        if not reason_text:
            raise ValueError("A reason is required to revert a memory revision")
        with self._lock:
            self._ensure_open()
            try:
                self._db.execute("BEGIN IMMEDIATE")
                row = self._db.execute(
                    "SELECT * FROM personal_memories WHERE memory_id=?", (str(memory_id),)
                ).fetchone()
                if row is None:
                    self._db.rollback()
                    return None
                revision = self._db.execute(
                    """SELECT new_values_json FROM memory_content_revisions
                       WHERE revision_id=? AND memory_id=?""",
                    (int(revision_id), str(memory_id)),
                ).fetchone()
                if revision is None:
                    raise KeyError(f"Unknown revision {revision_id} for memory {memory_id}")
                old_values = _content_snapshot_from_row(row)
                if expected_current is not None:
                    expected = _normalise_content_snapshot(expected_current)
                    if expected != old_values:
                        raise MemoryRevisionConflict(
                            "This memory changed after the editor was opened. Reload it before reverting."
                        )
                target = _normalise_content_snapshot(json.loads(revision["new_values_json"]))
                if target == old_values:
                    self._db.commit()
                    return self._memory_dict(row)
                changed_at = _utc_now()
                self._db.execute(
                    """UPDATE personal_memories
                       SET title=?,summary=?,content=?,tags_json=?
                       WHERE memory_id=?""",
                    (target["title"], target["summary"], target["content"],
                     _json(target["tags"]), str(memory_id)),
                )
                self._db.execute(
                    "DELETE FROM personal_memory_embeddings WHERE memory_id=?",
                    (str(memory_id),),
                )
                self._db.execute(
                    """INSERT INTO memory_content_revisions(
                           memory_id,revision_type,source,reason,old_values_json,new_values_json,changed_at
                       ) VALUES(?, 'revert', 'manual', ?, ?, ?, ?)""",
                    (str(memory_id), reason_text, _json(old_values), _json(target), changed_at),
                )
                self._db.commit()
            except Exception:
                self._db.rollback()
                raise
        return self.get_memory(str(memory_id))

    def find_memories_by_source_event(
        self, event_id: str, *, limit: int = 20
    ) -> list[dict[str, Any]]:
        """Return curated memories derived from one immutable experience event."""
        with self._lock:
            self._ensure_open()
            rows = self._db.execute(
                """SELECT m.* FROM personal_memories m
                   JOIN memory_source_events s ON s.memory_id=m.memory_id
                   WHERE s.event_id=?
                   ORDER BY m.significance DESC,m.occurred_at DESC
                   LIMIT ?""",
                (str(event_id), max(1, min(int(limit), 100))),
            ).fetchall()
            return [self._memory_dict(row) for row in rows]

    def get_memory(self, memory_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            self._ensure_open()
            row = self._db.execute("SELECT * FROM personal_memories WHERE memory_id=?", (str(memory_id),)).fetchone()
            return self._memory_dict(row) if row else None

    def set_memory_status(self, memory_id: str, status: str, *, reason: str = "") -> bool:
        state = str(status or "").strip().casefold()
        if state not in MEMORY_STATUSES:
            raise ValueError(f"Unsupported memory status: {status}")
        with self._lock:
            self._ensure_open()
            try:
                row = self._db.execute("SELECT status FROM personal_memories WHERE memory_id=?", (str(memory_id),)).fetchone()
                if row is None:
                    self._db.rollback()
                    return False
                old = str(row["status"])
                if old != state:
                    self._db.execute("UPDATE personal_memories SET status=? WHERE memory_id=?", (state, str(memory_id)))
                    self._db.execute("INSERT INTO memory_status_history(memory_id,old_status,new_status,reason,changed_at) VALUES(?,?,?,?,?)",
                                     (str(memory_id), old, state, _clean(reason, 500), _utc_now()))
                self._db.commit()
                return True
            except Exception:
                self._db.rollback()
                raise

    def relate_memories(
        self, from_memory_id: str, to_memory_id: str, relation_type: str, *,
        reason: str, source: str = "manual",
    ) -> dict[str, Any]:
        """Record a directed, auditable relation between two curated memories.

        Contradictions mark both records contested. superseded_by and duplicate_of
        mark the source/older record superseded. No memory or provenance is deleted.
        """
        left = str(from_memory_id or "").strip()
        right = str(to_memory_id or "").strip()
        kind = str(relation_type or "").strip().casefold()
        origin = str(source or "").strip().casefold()
        note = _clean(reason, 500)
        if not left or not right:
            raise ValueError("Both memory IDs are required")
        if left == right:
            raise ValueError("A memory cannot be related to itself")
        if kind not in MEMORY_RELATION_TYPES:
            raise ValueError(f"Unsupported memory relation: {relation_type}")
        if origin not in MEMORY_RELATION_SOURCES:
            raise ValueError(f"Unsupported relation source: {source}")
        if not note:
            raise ValueError("A reason is required for a memory relation")

        with self._lock:
            self._ensure_open()
            try:
                self._db.execute("BEGIN IMMEDIATE")
                records = self._db.execute(
                    "SELECT memory_id,status FROM personal_memories WHERE memory_id IN (?,?)",
                    (left, right),
                ).fetchall()
                by_id = {str(row["memory_id"]): str(row["status"]) for row in records}
                if left not in by_id or right not in by_id:
                    raise KeyError("Both related memories must exist")
                now = _utc_now()
                existing = self._db.execute(
                    """SELECT * FROM memory_relations
                       WHERE from_memory_id=? AND to_memory_id=? AND relation_type=?""",
                    (left, right, kind),
                ).fetchone()
                if existing is not None and str(existing["status"]) == "active":
                    result = dict(existing)
                    result["created"] = False
                    self._db.commit()
                    return result

                if existing is None:
                    cursor = self._db.execute(
                        """INSERT INTO memory_relations(
                               from_memory_id,to_memory_id,relation_type,source,reason,
                               status,created_at,updated_at
                           ) VALUES(?,?,?,?,?,'active',?,?)""",
                        (left, right, kind, origin, note, now, now),
                    )
                    relation_id = int(cursor.lastrowid)
                    old_relation_status = None
                else:
                    relation_id = int(existing["relation_id"])
                    old_relation_status = str(existing["status"])
                    self._db.execute(
                        """UPDATE memory_relations
                           SET status='active',source=?,updated_at=?
                           WHERE relation_id=?""",
                        (origin, now, relation_id),
                    )
                self._db.execute(
                    """INSERT INTO memory_relation_history(
                           relation_id,old_status,new_status,reason,changed_at
                       ) VALUES(?,?,'active',?,?)""",
                    (relation_id, old_relation_status, note, now),
                )

                affected: list[tuple[str, str]] = []
                if kind == "contradicts":
                    affected = [
                        (left, f"Contradicts memory {right}: {note}"),
                        (right, f"Contradicts memory {left}: {note}"),
                    ]
                    target_status = "contested"
                elif kind in {"superseded_by", "duplicate_of"}:
                    affected = [(left, f"{kind} memory {right}: {note}")]
                    target_status = "superseded"
                else:
                    target_status = ""

                for memory_id, status_reason in affected:
                    old_status = by_id[memory_id]
                    if old_status != target_status:
                        self._db.execute(
                            "UPDATE personal_memories SET status=? WHERE memory_id=?",
                            (target_status, memory_id),
                        )
                        self._db.execute(
                            """INSERT INTO memory_status_history(
                                   memory_id,old_status,new_status,reason,changed_at
                               ) VALUES(?,?,?,?,?)""",
                            (memory_id, old_status, target_status, _clean(status_reason, 500), now),
                        )

                row = self._db.execute(
                    "SELECT * FROM memory_relations WHERE relation_id=?", (relation_id,)
                ).fetchone()
                self._db.commit()
                result = dict(row)
                result["created"] = old_relation_status is None
                return result
            except Exception:
                self._db.rollback()
                raise

    def retract_memory_relation(self, relation_id: int, *, reason: str) -> bool:
        """Retract a relation without deleting it or silently restoring memory statuses."""
        note = _clean(reason, 500)
        if not note:
            raise ValueError("A reason is required to retract a memory relation")
        with self._lock:
            self._ensure_open()
            try:
                self._db.execute("BEGIN IMMEDIATE")
                row = self._db.execute(
                    "SELECT status FROM memory_relations WHERE relation_id=?",
                    (int(relation_id),),
                ).fetchone()
                if row is None:
                    self._db.rollback()
                    return False
                old_status = str(row["status"])
                if old_status == "active":
                    now = _utc_now()
                    self._db.execute(
                        """UPDATE memory_relations SET status='retracted',updated_at=?
                           WHERE relation_id=?""",
                        (now, int(relation_id)),
                    )
                    self._db.execute(
                        """INSERT INTO memory_relation_history(
                               relation_id,old_status,new_status,reason,changed_at
                           ) VALUES(?,?,'retracted',?,?)""",
                        (int(relation_id), old_status, note, now),
                    )
                self._db.commit()
                return True
            except Exception:
                self._db.rollback()
                raise

    def list_memory_relations(
        self, memory_id: str, *, include_retracted: bool = True,
    ) -> list[dict[str, Any]]:
        """List both incoming and outgoing relations with the linked memory."""
        states = "" if include_retracted else " AND r.status='active'"
        with self._lock:
            self._ensure_open()
            rows = self._db.execute(
                f"""SELECT r.relation_id,r.from_memory_id,r.to_memory_id,r.relation_type,
                           r.source,r.reason,r.status,r.created_at,r.updated_at,
                           'outgoing' AS direction,
                           other.memory_id AS related_memory_id,
                           other.title AS related_title,other.status AS related_status
                    FROM memory_relations r
                    JOIN personal_memories other ON other.memory_id=r.to_memory_id
                    WHERE r.from_memory_id=?{states}
                    UNION ALL
                    SELECT r.relation_id,r.from_memory_id,r.to_memory_id,r.relation_type,
                           r.source,r.reason,r.status,r.created_at,r.updated_at,
                           'incoming' AS direction,
                           other.memory_id AS related_memory_id,
                           other.title AS related_title,other.status AS related_status
                    FROM memory_relations r
                    JOIN personal_memories other ON other.memory_id=r.from_memory_id
                    WHERE r.to_memory_id=?{states}
                    ORDER BY created_at,relation_id""",
                (str(memory_id), str(memory_id)),
            ).fetchall()
            return [dict(row) for row in rows]

    def get_memory_relation_history(self, relation_id: int) -> list[dict[str, Any]]:
        with self._lock:
            self._ensure_open()
            rows = self._db.execute(
                """SELECT old_status,new_status,reason,changed_at
                   FROM memory_relation_history
                   WHERE relation_id=? ORDER BY history_id""",
                (int(relation_id),),
            ).fetchall()
            return [dict(row) for row in rows]

    def get_memory_status_history(self, memory_id: str) -> list[dict[str, Any]]:
        with self._lock:
            self._ensure_open()
            rows = self._db.execute("SELECT old_status,new_status,reason,changed_at FROM memory_status_history WHERE memory_id=? ORDER BY history_id",
                                    (str(memory_id),)).fetchall()
            return [dict(row) for row in rows]

    def list_memories(self, *, entity_ids: Optional[Iterable[str]] = None,
                      memory_types: Optional[Iterable[str]] = None,
                      statuses: Optional[Iterable[str]] = ("active", "tentative", "contested"),
                      limit: int = 100) -> list[dict[str, Any]]:
        entities = list(dict.fromkeys(str(x) for x in (entity_ids or ()) if str(x)))
        types = [str(x).strip().casefold() for x in (memory_types or ()) if str(x).strip()]
        states = [str(x).strip().casefold() for x in statuses] if statuses is not None else []
        if any(x not in MEMORY_TYPES for x in types) or any(x not in MEMORY_STATUSES for x in states):
            raise ValueError("Unsupported memory filter")
        clauses, params, join = [], [], ""
        if states:
            clauses.append("m.status IN (" + ",".join("?" for _ in states) + ")")
            params.extend(states)
        if types:
            clauses.append("m.memory_type IN (" + ",".join("?" for _ in types) + ")")
            params.extend(types)
        if entities:
            join = " JOIN memory_entities me ON me.memory_id=m.memory_id"
            clauses.append("me.entity_id IN (" + ",".join("?" for _ in entities) + ")")
            params.extend(entities)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with self._lock:
            self._ensure_open()
            rows = self._db.execute("SELECT DISTINCT m.* FROM personal_memories m" + join + where +
                                    " ORDER BY m.significance DESC,m.occurred_at DESC LIMIT ?",
                                    params + [max(1, min(int(limit), 500))]).fetchall()
            return [self._memory_dict(row) for row in rows]

    def search_memories(self, query: str, *, limit: int = 80) -> list[dict[str, Any]]:
        tokens = list(dict.fromkeys(search_tokens(query, minimum_length=2)))[:16]
        if not tokens:
            return []
        cap = max(1, min(int(limit), 300))
        with self._lock:
            self._ensure_open()
            rows = []
            if self._fts_available:
                match = " OR ".join('"' + t.replace('"', '""') + '"*' for t in tokens)
                try:
                    rows = self._db.execute(
                        """SELECT m.* FROM memory_fts f JOIN personal_memories m ON m.memory_id=f.memory_id
                           WHERE memory_fts MATCH ? AND m.status IN ('active','tentative','contested')
                           ORDER BY bm25(memory_fts),m.significance DESC LIMIT ?""", (match, cap)).fetchall()
                except sqlite3.OperationalError:
                    rows = []
            if not rows:
                pool = self._db.execute(
                    """SELECT * FROM personal_memories WHERE status IN ('active','tentative','contested')
                       ORDER BY significance DESC,occurred_at DESC LIMIT 5000""").fetchall()
                for row in pool:
                    haystack = " ".join((row["title"], row["summary"], row["content"], row["tags_json"])).casefold()
                    if any(token in haystack for token in tokens):
                        rows.append(row)
                    if len(rows) >= cap:
                        break
            return [self._memory_dict(row) for row in rows]


    def save_memory_embedding(
        self, memory_id: str, model_id: str, text_hash: str, embedding: Iterable[Any]
    ) -> None:
        """Persist one normalized vector for an immutable curated memory."""
        uid = str(memory_id or "").strip()
        model = _clean(model_id, 200)
        digest = _clean(text_hash, 128)
        if not uid or not model or not digest:
            raise ValueError("memory_id, model_id and text_hash are required")
        try:
            values = tuple(float(value) for value in embedding)
        except (TypeError, ValueError) as error:
            raise ValueError("embedding must contain numeric values") from error
        if not values or len(values) > 8192 or any(not math.isfinite(value) for value in values):
            raise ValueError("embedding has invalid dimensions or values")
        vector_blob = struct.pack("<" + ("f" * len(values)), *values)
        with self._lock:
            self._ensure_open()
            try:
                if not self._db.execute(
                    "SELECT 1 FROM personal_memories WHERE memory_id=?", (uid,)
                ).fetchone():
                    raise KeyError(f"Unknown memory: {uid}")
                self._db.execute(
                    """INSERT INTO personal_memory_embeddings
                       (memory_id,model_id,text_hash,dimensions,vector_blob,created_at)
                       VALUES(?,?,?,?,?,?)
                       ON CONFLICT(memory_id,model_id) DO UPDATE SET
                         text_hash=excluded.text_hash,
                         dimensions=excluded.dimensions,
                         vector_blob=excluded.vector_blob,
                         created_at=excluded.created_at""",
                    (uid, model, digest, len(values), sqlite3.Binary(vector_blob), _utc_now()),
                )
                self._db.commit()
            except Exception:
                self._db.rollback()
                raise

    def get_memory_embedding_hashes(self, model_id: str) -> dict[str, str]:
        model = _clean(model_id, 200)
        if not model:
            return {}
        with self._lock:
            self._ensure_open()
            rows = self._db.execute(
                "SELECT memory_id,text_hash FROM personal_memory_embeddings WHERE model_id=?",
                (model,),
            ).fetchall()
            return {str(row["memory_id"]): str(row["text_hash"]) for row in rows}

    def list_memories_missing_embeddings(
        self, model_id: str, *,
        statuses: Optional[Iterable[str]] = ("active", "tentative", "contested"),
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        model = _clean(model_id, 200)
        if not model:
            return []
        states = [str(item).strip().casefold() for item in statuses] if statuses is not None else []
        if any(item not in MEMORY_STATUSES for item in states):
            raise ValueError("Unsupported memory status filter")
        clauses, params = [], []
        if states:
            clauses.append("m.status IN (" + ",".join("?" for _ in states) + ")")
            params.extend(states)
        clauses.append(
            "NOT EXISTS (SELECT 1 FROM personal_memory_embeddings e "
            "WHERE e.memory_id=m.memory_id AND e.model_id=?)"
        )
        params.append(model)
        with self._lock:
            self._ensure_open()
            rows = self._db.execute(
                "SELECT m.* FROM personal_memories m WHERE " + " AND ".join(clauses) +
                " ORDER BY m.significance DESC,m.occurred_at DESC LIMIT ?",
                params + [max(1, min(int(limit), 32))],
            ).fetchall()
            return [self._memory_dict(row) for row in rows]

    def list_memory_embeddings(
        self, model_id: str, *,
        statuses: Optional[Iterable[str]] = ("active", "tentative", "contested"),
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        model = _clean(model_id, 200)
        if not model:
            return []
        states = [str(item).strip().casefold() for item in statuses] if statuses is not None else []
        if any(item not in MEMORY_STATUSES for item in states):
            raise ValueError("Unsupported memory status filter")
        clauses, params = ["e.model_id=?"], [model]
        if states:
            clauses.append("m.status IN (" + ",".join("?" for _ in states) + ")")
            params.extend(states)
        with self._lock:
            self._ensure_open()
            rows = self._db.execute(
                """SELECT m.*,e.text_hash AS embedding_text_hash,
                          e.dimensions AS embedding_dimensions,e.vector_blob AS embedding_blob
                   FROM personal_memory_embeddings e
                   JOIN personal_memories m ON m.memory_id=e.memory_id
                   WHERE """ + " AND ".join(clauses) +
                " ORDER BY m.significance DESC,m.occurred_at DESC LIMIT ?",
                params + [max(1, min(int(limit), 2000))],
            ).fetchall()
            result = []
            for row in rows:
                dimensions = int(row["embedding_dimensions"])
                blob = bytes(row["embedding_blob"] or b"")
                if dimensions < 1 or dimensions > 8192 or len(blob) != dimensions * 4:
                    continue
                try:
                    vector = struct.unpack("<" + ("f" * dimensions), blob)
                except struct.error:
                    continue
                result.append({
                    "memory": self._memory_dict(row),
                    "text_hash": str(row["embedding_text_hash"]),
                    "embedding": vector,
                })
            return result

    def queue_pending_identity_confirmation(
        self, entity_id: str, observed_alias: str, *,
        namespace: str = "", source_ref: str = "",
    ) -> dict[str, Any]:
        """Remember that V may need to ask who is behind an observed nickname."""
        uid = str(entity_id or "").strip()
        alias = _clean(observed_alias, 240)
        normalized = _normalise_alias(alias)
        scope = _clean(namespace, 240)
        if not uid or not normalized:
            raise ValueError("entity_id and observed_alias are required")
        with self._lock:
            self._ensure_open()
            entity = self._db.execute(
                "SELECT entity_type,metadata_json FROM entities WHERE entity_id=?",
                (uid,),
            ).fetchone()
            if entity is None:
                raise KeyError(f"Unknown entity: {uid}")
            if entity["entity_type"] != "person":
                raise ValueError("Only person entities can await identity confirmation")
            metadata = json.loads(entity["metadata_json"] or "{}")
            if metadata.get("identity_status") == "confirmed":
                raise ValueError("A confirmed identity cannot be queued for confirmation")
            now = _utc_now()
            pending_id = uuid.uuid5(
                uuid.NAMESPACE_URL, f"v-pending-identity:{uid}:{normalized}:{scope}"
            ).hex
            self._db.execute(
                """INSERT INTO pending_identity_confirmations
                   (pending_id,entity_id,observed_alias,normalized_alias,namespace,status,
                    created_at,updated_at,source_ref)
                   VALUES(?,?,?,?,?,'pending',?,?,?)
                   ON CONFLICT(entity_id,normalized_alias,namespace) DO UPDATE SET
                     status='pending',created_at=excluded.created_at,
                     updated_at=excluded.updated_at,source_ref=excluded.source_ref,
                     question_asked_at=NULL""",
                (pending_id, uid, alias, normalized, scope, now, now, _clean(source_ref, 240)),
            )
            row = self._db.execute(
                "SELECT * FROM pending_identity_confirmations WHERE pending_id=?",
                (pending_id,),
            ).fetchone()
            self._db.commit()
            return dict(row)

    def mark_identity_question_asked(
        self, entity_id: str, observed_alias: str, *, namespace: str = "",
    ) -> bool:
        """Mark that V actually asked who is behind this observed nickname."""
        uid = str(entity_id or "").strip()
        normalized = _normalise_alias(observed_alias)
        scope = _clean(namespace, 240)
        if not uid or not normalized:
            return False
        with self._lock:
            self._ensure_open()
            now = _utc_now()
            cursor = self._db.execute(
                """UPDATE pending_identity_confirmations
                   SET question_asked_at=?,updated_at=?
                   WHERE entity_id=? AND normalized_alias=? AND namespace=? AND status='pending'""",
                (now, now, uid, normalized, scope),
            )
            self._db.commit()
            return cursor.rowcount > 0

    def list_pending_identity_confirmations(self, *, limit: int = 5) -> list[dict[str, Any]]:
        with self._lock:
            self._ensure_open()
            rows = self._db.execute(
                """SELECT p.pending_id,p.entity_id,p.observed_alias,p.namespace,
                          p.status,p.created_at,p.source_ref,p.question_asked_at,
                          e.canonical_name,e.metadata_json
                   FROM pending_identity_confirmations p
                   JOIN entities e ON e.entity_id=p.entity_id
                   WHERE p.status='pending'
                   ORDER BY p.created_at DESC,p.pending_id
                   LIMIT ?""",
                (max(1, min(int(limit), 20)),),
            ).fetchall()
            return [{
                "pending_id": row["pending_id"],
                "entity_id": row["entity_id"],
                "observed_alias": row["observed_alias"],
                "namespace": row["namespace"],
                "status": row["status"],
                "created_at": row["created_at"],
                "source_ref": row["source_ref"],
                "question_asked_at": row["question_asked_at"],
                "canonical_name": row["canonical_name"],
                "metadata": json.loads(row["metadata_json"] or "{}"),
            } for row in rows]

    def confirm_pending_identity(
        self, pending_id: str, canonical_name: str, *,
        aliases: Optional[Iterable[str]] = None,
        confirmation_source: str = "user_report",
        source_ref: str = "",
        confidence: float = 1.0,
    ) -> dict[str, Any]:
        pending_key = str(pending_id or "").strip()
        with self._lock:
            self._ensure_open()
            row = self._db.execute(
                "SELECT entity_id,status FROM pending_identity_confirmations WHERE pending_id=?",
                (pending_key,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown pending identity: {pending_key}")
            if row["status"] != "pending":
                return {"confirmed": False, "reason": "already_resolved", "pending_id": pending_key}
            # RLock keeps competing confirmations serialized while the identity
            # update writes its audit record and the pending question is closed.
            entity = self.confirm_entity_identity(
                row["entity_id"], canonical_name, aliases=aliases,
                confirmation_source=confirmation_source, source_ref=source_ref,
                confidence=confidence,
            )
            now = _utc_now()
            self._db.execute(
                """UPDATE pending_identity_confirmations
                   SET status='confirmed',updated_at=?,resolved_at=?,source_ref=?
                   WHERE pending_id=? AND status='pending'""",
                (now, now, _clean(source_ref, 240), pending_key),
            )
            self._db.commit()
        return {
            "confirmed": True, "pending_id": pending_key,
            "entity": entity,
        }

    def dismiss_pending_identity_confirmation(self, pending_id: str, *, reason: str = "") -> bool:
        with self._lock:
            self._ensure_open()
            cursor = self._db.execute(
                """UPDATE pending_identity_confirmations
                   SET status='dismissed',updated_at=?,resolved_at=?,source_ref=?
                   WHERE pending_id=? AND status='pending'""",
                (_utc_now(), _utc_now(), _clean(reason, 240), str(pending_id or "").strip()),
            )
            self._db.commit()
            return cursor.rowcount > 0

    def confirm_entity_identity(
        self, entity_id: str, canonical_name: str, *,
        aliases: Optional[Iterable[str]] = None,
        confirmation_source: str = "user_report",
        source_ref: str = "",
        confidence: float = 1.0,
        globalize_observed_aliases: bool = True,
    ) -> dict[str, Any]:
        """Confirm a person's identity while preserving all previously observed names.

        This is an explicit operation, intended for a clear user confirmation or
        another trusted source. It never merges two existing entity records.
        Existing aliases may be promoted to global aliases; collisions therefore
        remain visible as ambiguous resolutions rather than silent merges.
        """
        uid = str(entity_id or "").strip()
        name = _clean(canonical_name, 240)
        source = str(confirmation_source or "").strip().casefold()
        if not uid or not name:
            raise ValueError("entity_id and canonical_name are required")
        if source not in {"user_report", "manual"}:
            raise ValueError("Identity confirmation requires user_report or manual provenance")
        score = _score(confidence, "confidence")
        if score <= 0:
            raise ValueError("Identity confirmation confidence must be greater than zero")
        provided_aliases = []
        seen_aliases = set()
        for raw_alias in aliases or ():
            alias_text = _clean(raw_alias, 240)
            alias_key = _normalise_alias(alias_text)
            if alias_key and alias_key not in seen_aliases:
                seen_aliases.add(alias_key)
                provided_aliases.append(alias_text)
            if len(provided_aliases) >= 32:
                break
        now = _utc_now()
        with self._lock:
            self._ensure_open()
            try:
                row = self._db.execute(
                    "SELECT entity_type,canonical_name,metadata_json FROM entities WHERE entity_id=?",
                    (uid,),
                ).fetchone()
                if row is None:
                    raise KeyError(f"Unknown entity: {uid}")
                if row["entity_type"] != "person":
                    raise ValueError("Only person entities can receive identity confirmation")
                old_name = str(row["canonical_name"])
                metadata = json.loads(row["metadata_json"] or "{}")
                if not isinstance(metadata, dict):
                    metadata = {}
                metadata.update({
                    "identity_status": "confirmed",
                    "identity_confirmed_at": now,
                    "identity_confirmation_source": source,
                    "identity_confirmation_source_ref": _clean(source_ref, 240),
                    "identity_confidence": score,
                })
                existing_aliases = self._db.execute(
                    "SELECT DISTINCT alias FROM entity_aliases WHERE entity_id=?",
                    (uid,),
                ).fetchall()
                aliases_to_promote = []
                if globalize_observed_aliases:
                    aliases_to_promote.extend(str(item["alias"]) for item in existing_aliases)
                aliases_to_promote.extend(provided_aliases)
                aliases_to_promote.append(name)
                aliases_to_promote = list(dict.fromkeys(
                    item for item in aliases_to_promote if _normalise_alias(item)
                ))
                self._db.execute(
                    "UPDATE entities SET canonical_name=?,metadata_json=?,updated_at=? WHERE entity_id=?",
                    (name, _json(metadata), now, uid),
                )
                for alias in aliases_to_promote:
                    self._insert_alias(uid, alias, "", source, score)
                self._db.execute(
                    """INSERT INTO entity_identity_history
                       (entity_id,old_canonical_name,new_canonical_name,confirmation_source,
                        source_ref,confidence,aliases_json,changed_at)
                       VALUES(?,?,?,?,?,?,?,?)""",
                    (uid, old_name, name, source, _clean(source_ref, 240),
                     score, _json(aliases_to_promote), now),
                )
                self._db.commit()
            except Exception:
                self._db.rollback()
                raise
        return self.get_entity(uid)  # type: ignore[return-value]

    def get_entity_identity_history(self, entity_id: str) -> list[dict[str, Any]]:
        with self._lock:
            self._ensure_open()
            rows = self._db.execute(
                """SELECT old_canonical_name,new_canonical_name,confirmation_source,
                          source_ref,confidence,aliases_json,changed_at
                   FROM entity_identity_history WHERE entity_id=?
                   ORDER BY history_id""",
                (str(entity_id),),
            ).fetchall()
            return [{
                "old_canonical_name": row["old_canonical_name"],
                "new_canonical_name": row["new_canonical_name"],
                "confirmation_source": row["confirmation_source"],
                "source_ref": row["source_ref"],
                "confidence": float(row["confidence"]),
                "aliases": json.loads(row["aliases_json"] or "[]"),
                "changed_at": row["changed_at"],
            } for row in rows]

    def get_relationship_profile(self, entity_id: str) -> Optional[dict[str, Any]]:
        """Return independent evidence-backed relationship dimensions for a person."""
        with self._lock:
            self._ensure_open()
            entity = self._db.execute(
                "SELECT entity_type,canonical_name FROM entities WHERE entity_id=?",
                (str(entity_id),),
            ).fetchone()
            if entity is None:
                return None
            if entity["entity_type"] != "person":
                raise ValueError("Relationship profiles are only defined for person entities")
            rows = self._db.execute(
                "SELECT dimension,value,confidence,evidence_count,updated_at "
                "FROM relationship_dimensions WHERE entity_id=?",
                (str(entity_id),),
            ).fetchall()
            by_dimension = {row["dimension"]: row for row in rows}
            dimensions = {}
            for dimension, default_value in RELATIONSHIP_DEFAULTS.items():
                row = by_dimension.get(dimension)
                dimensions[dimension] = {
                    "value": float(row["value"]) if row else default_value,
                    "confidence": float(row["confidence"]) if row else 0.0,
                    "evidence_count": int(row["evidence_count"]) if row else 0,
                    "updated_at": row["updated_at"] if row else None,
                    "known": bool(row and row["evidence_count"]),
                }
            return {
                "entity_id": str(entity_id),
                "canonical_name": entity["canonical_name"],
                "dimensions": dimensions,
            }

    def apply_relationship_update(
        self, entity_id: str, dimension: str, delta: float, *,
        confidence: float, source_event_id: str, rationale: str = "",
    ) -> dict[str, Any]:
        """Apply one V-reviewed, event-backed change to a single relationship dimension.

        The per-event uniqueness constraint makes retries idempotent. Updates
        from different dimensions remain independent; there is no scalar score.
        """
        uid, kind = str(entity_id or "").strip(), str(dimension or "").strip().casefold()
        if kind not in RELATIONSHIP_DIMENSIONS:
            raise ValueError(f"Unsupported relationship dimension: {dimension}")
        change = float(delta)
        if not math.isfinite(change) or not -0.2 <= change <= 0.2 or change == 0:
            raise ValueError("relationship delta must be finite, non-zero, and in [-0.2, 0.2]")
        if kind == "familiarity" and change < 0:
            raise ValueError("familiarity cannot decrease through an experience update")
        evidence_confidence = _score(confidence, "confidence")
        if evidence_confidence <= 0:
            raise ValueError("relationship confidence must be greater than zero")
        source_event = str(source_event_id or "").strip()
        if not source_event:
            raise ValueError("source_event_id is required")
        with self._lock:
            self._ensure_open()
            try:
                entity = self._db.execute(
                    "SELECT entity_type FROM entities WHERE entity_id=?", (uid,)
                ).fetchone()
                if entity is None:
                    raise KeyError(f"Unknown entity: {uid}")
                if entity["entity_type"] != "person":
                    raise ValueError("Relationship updates require a person entity")
                event = self._db.execute(
                    "SELECT 1 FROM experience_events WHERE event_id=?", (source_event,)
                ).fetchone()
                if event is None:
                    raise KeyError(f"Unknown source event: {source_event}")
                linked = self._db.execute(
                    "SELECT 1 FROM event_entities WHERE event_id=? AND entity_id=?",
                    (source_event, uid),
                ).fetchone()
                if linked is None:
                    raise ValueError("Source event is not linked to the person being updated")
                previous_update = self._db.execute(
                    """SELECT old_value,new_value,confidence,rationale,recorded_at
                       FROM relationship_evidence
                       WHERE entity_id=? AND dimension=? AND source_event_id=?""",
                    (uid, kind, source_event),
                ).fetchone()
                if previous_update is not None:
                    profile = self.get_relationship_profile(uid)
                    return {
                        "applied": False, "reason": "duplicate_source_event",
                        "entity_id": uid, "dimension": kind,
                        "old_value": float(previous_update["old_value"]),
                        "new_value": float(previous_update["new_value"]),
                        "profile": profile,
                    }
                row = self._db.execute(
                    "SELECT value,confidence,evidence_count FROM relationship_dimensions "
                    "WHERE entity_id=? AND dimension=?", (uid, kind)
                ).fetchone()
                old_value = float(row["value"]) if row else RELATIONSHIP_DEFAULTS[kind]
                old_confidence = float(row["confidence"]) if row else 0.0
                old_count = int(row["evidence_count"]) if row else 0
                new_value = max(0.0, min(1.0, old_value + change * evidence_confidence))
                new_confidence = 1.0 - ((1.0 - old_confidence) * (1.0 - evidence_confidence))
                now = _utc_now()
                self._db.execute(
                    """INSERT INTO relationship_evidence
                       (evidence_id,entity_id,dimension,delta,confidence,source_event_id,
                        rationale,old_value,new_value,recorded_at)
                       VALUES(?,?,?,?,?,?,?,?,?,?)""",
                    (uuid.uuid4().hex, uid, kind, change, evidence_confidence, source_event,
                     _clean(rationale, 700), old_value, new_value, now),
                )
                self._db.execute(
                    """INSERT INTO relationship_dimensions
                       (entity_id,dimension,value,confidence,evidence_count,updated_at)
                       VALUES(?,?,?,?,?,?)
                       ON CONFLICT(entity_id,dimension) DO UPDATE SET
                         value=excluded.value, confidence=excluded.confidence,
                         evidence_count=excluded.evidence_count, updated_at=excluded.updated_at""",
                    (uid, kind, new_value, new_confidence, old_count + 1, now),
                )
                self._db.commit()
                profile = self.get_relationship_profile(uid)
                return {
                    "applied": True, "reason": "", "entity_id": uid, "dimension": kind,
                    "old_value": old_value, "new_value": new_value,
                    "delta": change, "confidence": evidence_confidence,
                    "source_event_id": source_event, "rationale": _clean(rationale, 700),
                    "profile": profile,
                }
            except Exception:
                self._db.rollback()
                raise

    def get_relationship_history(
        self, entity_id: str, *, dimension: Optional[str] = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        clauses, params = ["entity_id=?"], [str(entity_id)]
        if dimension is not None:
            kind = str(dimension).strip().casefold()
            if kind not in RELATIONSHIP_DIMENSIONS:
                raise ValueError(f"Unsupported relationship dimension: {dimension}")
            clauses.append("dimension=?")
            params.append(kind)
        with self._lock:
            self._ensure_open()
            rows = self._db.execute(
                "SELECT dimension,delta,confidence,source_event_id,rationale,old_value,new_value,recorded_at "
                "FROM relationship_evidence WHERE " + " AND ".join(clauses) +
                " ORDER BY recorded_at DESC,evidence_id DESC LIMIT ?",
                params + [max(1, min(int(limit), 500))],
            ).fetchall()
            return [dict(row) for row in rows]

    def get_status_counts(self) -> dict[str, int]:
        with self._lock:
            self._ensure_open()
            return {str(row["status"]): int(row["count"]) for row in self._db.execute(
                "SELECT status,COUNT(*) AS count FROM personal_memories GROUP BY status").fetchall()}
