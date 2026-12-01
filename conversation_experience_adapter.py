"""Convert a reviewed session episode into a bounded durable-experience observation.

Raw chat remains session-only. This adapter forwards only the episode summary,
its provenance links, and context flags to the existing ExperienceEngine.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from experience_engine import ExperienceObservation

_ALLOWED_CONTEXT_FLAGS = frozenset({"test", "roleplay", "hypothetical", "quoted"})


def observation_from_session_episode(episode: Mapping[str, Any]) -> ExperienceObservation:
    """Build an idempotent observation from one session-level conversation episode."""
    if not isinstance(episode, Mapping):
        raise TypeError("episode must be a mapping")

    episode_uid = str(episode.get("episode_uid") or "").strip()
    title = " ".join(str(episode.get("title") or "").split()).strip()
    summary = " ".join(str(episode.get("summary") or "").split()).strip()
    if not episode_uid:
        raise ValueError("A session episode must have a stable episode_uid")
    if len(title) < 4 or not summary:
        raise ValueError("A session episode requires a title and summary")

    raw_sources = episode.get("source_message_uids") or ()
    if not isinstance(raw_sources, (list, tuple)):
        raise ValueError("source_message_uids must be a sequence")
    source_message_uids = []
    for value in raw_sources[:40]:
        uid = str(value or "").strip()
        if uid and uid not in source_message_uids:
            source_message_uids.append(uid)

    raw_tags = episode.get("tags") or ()
    if not isinstance(raw_tags, (list, tuple)):
        raw_tags = ()
    tags = []
    for value in raw_tags[:12]:
        tag = " ".join(str(value or "").split()).strip().casefold()
        if tag and tag not in tags:
            tags.append(tag[:48])

    raw_flags = episode.get("context_flags") or ()
    if not isinstance(raw_flags, (list, tuple)):
        raise ValueError("context_flags must be a sequence")
    context_flags = []
    for value in raw_flags:
        flag = str(value or "").strip().casefold()
        if flag in _ALLOWED_CONTEXT_FLAGS and flag not in context_flags:
            context_flags.append(flag)

    details = {
        "session_episode_uid": episode_uid,
        "session_id": str(episode.get("session_id") or ""),
        "source_message_uids": source_message_uids,
        "episode_title": title,
        "episode_tags": tags,
        "started_at": episode.get("started_at"),
        "ended_at": episode.get("ended_at"),
        "provenance_note": (
            "Сводка временного диалога; исходные реплики хранятся только в SessionMemory. "
            "Слова пользователя и ответы V должны оцениваться раздельно."
        ),
    }
    return ExperienceObservation(
        event_type="conversation_episode",
        summary=f"Эпизод разговора «{title}»: {summary}"[:1200],
        source_type="user_report",
        source_ref=episode_uid,
        confidence=0.82,
        observed_at=str(episode.get("ended_at") or episode.get("started_at") or ""),
        event_id=episode_uid,
        details=details,
        tags=tuple(tags),
        context_flags=tuple(context_flags),
        importance=0.45,
        novelty=0.40,
        future_relevance=0.45,
        relationship_impact=0.25,
        recurrence=0.10,
        explicit_capture=False,
    )
