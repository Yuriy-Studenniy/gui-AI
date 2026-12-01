"""Normalize meaningful Minecraft gameplay outcomes into personal experience."""
from __future__ import annotations

import hashlib
import uuid
from typing import Any, Iterable, Mapping, Optional

from experience_engine import ExperienceObservation

ALLOWED_MINECRAFT_EVENTS = frozenset({
    "mining_completed",
    "crafting_completed",
    "mob_defeated",
    "player_death",
})


def _clean(value: Any, limit: int = 180) -> str:
    return " ".join(str(value or "").split()).strip()[:limit]


def _integer(value: Any, minimum: int = 0, maximum: int = 1_000_000) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return minimum
    return max(minimum, min(number, maximum))


def _event_summary(kind: str, details: Mapping[str, Any]) -> str:
    if kind == "mining_completed":
        block = _clean(details.get("block_name"), 80) or "блоки"
        mined = _integer(details.get("mined"), 0, 1000)
        requested = _integer(details.get("requested"), 0, 1000)
        return f"V завершила добычу: {mined} из {requested} блоков {block}."
    if kind == "crafting_completed":
        item = _clean(details.get("item_name"), 100) or "предмет"
        count = _integer(details.get("craft_count"), 1, 100)
        return f"V успешно скрафтила {item} (операций крафта: {count})."
    if kind == "mob_defeated":
        mob = _clean(details.get("mob_name"), 100) or "моб"
        return f"V победила {mob} после собственной атаки."
    if kind == "player_death":
        return "V погибла в Minecraft."
    return ""


def _safe_details(kind: str, raw: Mapping[str, Any]) -> dict[str, Any]:
    common = {
        "event_type": kind,
        "source_event_id": _clean(raw.get("event_id"), 180),
        "occurred_at": _clean(raw.get("occurred_at"), 80),
    }
    if kind == "mining_completed":
        common.update({
            "block_name": _clean(raw.get("block_name"), 80),
            "requested": _integer(raw.get("requested"), 0, 1000),
            "mined": _integer(raw.get("mined"), 0, 1000),
            "completed": bool(raw.get("completed")),
            "aborted": bool(raw.get("aborted")),
            "elapsed_ms": _integer(raw.get("elapsed_ms"), 0, 86_400_000),
            "position": raw.get("position") if isinstance(raw.get("position"), Mapping) else {},
        })
    elif kind == "crafting_completed":
        common.update({
            "item_name": _clean(raw.get("item_name"), 100),
            "craft_count": _integer(raw.get("craft_count"), 1, 100),
            "crafting_table_used": bool(raw.get("crafting_table_used")),
        })
    elif kind == "mob_defeated":
        common.update({
            "mob_name": _clean(raw.get("mob_name"), 100),
            "mob_entity_id": _integer(raw.get("mob_entity_id"), 0, 2_147_483_647),
            "position": raw.get("position") if isinstance(raw.get("position"), Mapping) else {},
            "attack_age_ms": _integer(raw.get("attack_age_ms"), 0, 60_000),
        })
    elif kind == "player_death":
        common.update({
            "position": raw.get("position") if isinstance(raw.get("position"), Mapping) else {},
            "dimension": _clean(raw.get("dimension"), 80),
        })
    return common


def _get_or_create_minecraft_entity(runtime: Any) -> str:
    resolved = runtime.resolve_entity_alias("Minecraft")
    if resolved.get("status") == "matched":
        return str(resolved["candidates"][0]["entity_id"])
    if resolved.get("status") == "ambiguous":
        # Do not silently attach the experience to one of multiple game records.
        raise RuntimeError("Minecraft game entity alias is ambiguous")
    stable_id = uuid.uuid5(uuid.NAMESPACE_URL, "v-personal-experience:game:minecraft").hex
    try:
        entity = runtime.register_entity(
            "game", "Minecraft",
            aliases=["Minecraft Java Edition"],
            description="Minecraft game world and sessions experienced by V.",
            entity_id=stable_id,
            alias_source="manual",
            confidence=1.0,
        )
        return str(entity["entity_id"])
    except Exception:
        # Another thread may have created the canonical game entity concurrently.
        resolved = runtime.resolve_entity_alias("Minecraft")
        if resolved.get("status") == "matched":
            return str(resolved["candidates"][0]["entity_id"])
        raise


def prepare_minecraft_activity_observation(
    runtime: Any,
    events: Iterable[Mapping[str, Any]],
    namespace: str,
) -> Optional[ExperienceObservation]:
    """Build one reviewable episode candidate from a bounded batch of real outcomes.

    Only allow-listed completed outcomes are accepted. Polling snapshots,
    coordinates, hunger changes, intermediate digging and arbitrary chat text
    are intentionally excluded.
    """
    scope = _clean(namespace, 240)
    if not scope:
        raise ValueError("Minecraft namespace is required")

    raw_events = list(events or ())
    candidate_source_ids = [
        _clean(raw.get("event_id"), 180)
        for raw in raw_events
        if isinstance(raw, Mapping) and _clean(raw.get("event_id"), 180)
    ]
    processed_ids = runtime.get_processed_external_event_ids(candidate_source_ids)
    safe_events: list[dict[str, Any]] = []
    for raw in raw_events:
        if not isinstance(raw, Mapping):
            continue
        kind = _clean(raw.get("event_type"), 80).casefold()
        if kind not in ALLOWED_MINECRAFT_EVENTS:
            continue
        source_event_id = _clean(raw.get("event_id"), 180)
        if not source_event_id or source_event_id in processed_ids:
            continue
        details = dict(raw.get("details")) if isinstance(raw.get("details"), Mapping) else dict(raw)
        details.setdefault("event_id", source_event_id)
        details.setdefault("occurred_at", raw.get("occurred_at", ""))
        normalized = _safe_details(kind, details)
        if kind == "mining_completed" and normalized["mined"] <= 0:
            continue
        if kind == "crafting_completed" and not normalized["item_name"]:
            continue
        if kind == "mob_defeated" and not normalized["mob_name"]:
            continue
        safe_events.append(normalized)
        if len(safe_events) >= 30:
            break

    if not safe_events:
        return None

    session_ids = {
        _clean(raw.get("session_id"), 120)
        for raw in raw_events
        if isinstance(raw, Mapping) and _clean(raw.get("session_id"), 120)
    }
    session_id = next(iter(session_ids)) if len(session_ids) == 1 else scope

    summaries = [
        _event_summary(item["event_type"], item)
        for item in safe_events
    ]
    summaries = [item for item in summaries if item]
    if not summaries:
        return None

    source_ids = [item["source_event_id"] for item in safe_events]
    digest_source = "|".join((scope, session_id, *source_ids))
    digest = hashlib.sha256(digest_source.encode("utf-8")).hexdigest()[:32]
    event_id = f"minecraft:{digest}"

    if any(item["event_type"] == "player_death" for item in safe_events):
        importance = .9
    elif any(item["event_type"] == "mob_defeated" for item in safe_events):
        importance = .7
    elif any(item["event_type"] == "mining_completed" for item in safe_events):
        importance = .55
    else:
        importance = .4
    if len(safe_events) > 1:
        importance = min(.98, importance + min(.12, .03 * (len(safe_events) - 1)))

    game_entity_id = _get_or_create_minecraft_entity(runtime)
    occurred_at = next(
        (item["occurred_at"] for item in reversed(safe_events) if item["occurred_at"]),
        "",
    )
    return ExperienceObservation(
        event_type="minecraft_activity_episode",
        summary=" ".join(summaries),
        source_type="environment_observation",
        source_ref=session_id,
        confidence=.98,
        observed_at=occurred_at or None,
        event_id=event_id,
        details={
            "environment": "minecraft",
            "namespace": scope,
            "session_id": session_id,
            "source_event_ids": source_ids,
            "events": safe_events,
            "event_count": len(safe_events),
        },
        entities=({"entity_id": game_entity_id, "role": "game_world"},),
        tags=("minecraft", "gameplay", "personal_experience"),
        importance=importance,
        novelty=.65,
        future_relevance=.75,
        relationship_impact=0.0,
        recurrence=.15,
    )
