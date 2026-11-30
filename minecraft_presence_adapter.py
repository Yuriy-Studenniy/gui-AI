"""Minecraft participant-arrival adapter for V's provider-agnostic experience model."""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional

from experience_engine import ExperienceObservation


def prepare_minecraft_presence_observation(
    runtime: Any,
    player_names: Iterable[str],
    namespace: str,
) -> tuple[Optional[ExperienceObservation], tuple[Mapping[str, Any], ...]]:
    """Resolve arrivals without merging ambiguous identities.

    Unknown names are stored as scoped, explicitly unconfirmed observations.
    A unique exact match across namespaces may be linked to the known person;
    a cross-namespace collision remains ambiguous.
    """
    scope = " ".join(str(namespace or "").split()).strip()
    if not scope:
        raise ValueError("Minecraft namespace is required")

    names, seen = [], set()
    for raw in player_names or ():
        name = " ".join(str(raw or "").split()).strip()
        key = name.casefold()
        if name and key not in seen and len(name) <= 80:
            names.append(name)
            seen.add(key)
    if not names:
        return None, ()

    entity_links: list[dict[str, str]] = []
    resolutions: list[dict[str, Any]] = []
    for name in names:
        try:
            resolved = runtime.resolve_entity_alias(name, namespace=scope)
            if resolved.get("status") == "unknown":
                cross_environment = runtime.resolve_entity_alias(name)
                if cross_environment.get("status") == "ambiguous":
                    resolved = cross_environment
                elif cross_environment.get("status") == "matched":
                    global_candidate = (cross_environment.get("candidates") or [{}])[0]
                    global_metadata = global_candidate.get("metadata") or {}
                    # A unique *observed nickname* is not proof of cross-platform
                    # identity. Only confirmed people (or explicitly registered
                    # legacy entities without an unconfirmed marker) can match.
                    if global_metadata.get("identity_status") != "observed_unconfirmed":
                        resolved = cross_environment

            if resolved.get("status") == "matched":
                candidate = resolved["candidates"][0]
                entity_id = str(candidate["entity_id"])
                try:
                    runtime.add_entity_alias(
                        entity_id, name, namespace=scope,
                        source="environment_observation", confidence=.9,
                    )
                except Exception:
                    # Matching is still valid even if recording the extra alias
                    # fails; the current event retains the resolved entity link.
                    pass
                entity_links.append({"entity_id": entity_id, "role": "participant"})
                identity_status = (candidate.get("metadata") or {}).get("identity_status", "known")
                if identity_status == "observed_unconfirmed":
                    try:
                        runtime.queue_pending_identity_confirmation(
                            entity_id, name, namespace=scope, source_ref=scope
                        )
                    except Exception:
                        pass
                resolutions.append({
                    "name": name,
                    "status": "matched",
                    "entity_id": entity_id,
                    "canonical_name": candidate.get("canonical_name"),
                    "identity_status": identity_status,
                })
            elif resolved.get("status") == "ambiguous":
                resolutions.append({
                    "name": name,
                    "status": "ambiguous",
                    "candidates": [
                        {"entity_id": item.get("entity_id"),
                         "canonical_name": item.get("canonical_name")}
                        for item in resolved.get("candidates", [])[:5]
                    ],
                })
            else:
                entity = runtime.register_entity(
                    "person", name, namespace=scope,
                    alias_source="environment_observation", confidence=.9,
                    description="Впервые замеченное отображаемое имя; личность ещё не подтверждена.",
                    metadata={
                        "identity_status": "observed_unconfirmed",
                        "first_seen_source": "minecraft",
                        "source_namespace": scope,
                    },
                )
                entity_links.append({"entity_id": entity["entity_id"], "role": "participant"})
                runtime.queue_pending_identity_confirmation(
                    entity["entity_id"], name, namespace=scope, source_ref=scope
                )
                resolutions.append({
                    "name": name,
                    "status": "new_unconfirmed",
                    "entity_id": entity["entity_id"],
                    "canonical_name": entity["canonical_name"],
                })
        except Exception as error:
            resolutions.append({
                "name": name,
                "status": "unresolved",
                "error_type": type(error).__name__,
            })

    observation = ExperienceObservation(
        event_type="participant_presence",
        summary="В Minecraft появились игроки: " + ", ".join(names),
        source_type="environment_observation",
        source_ref=scope,
        confidence=.9,
        details={
            "environment": "minecraft",
            "namespace": scope,
            "arrivals": names,
            "identity_resolutions": resolutions,
        },
        entities=tuple(entity_links),
        tags=("minecraft", "participant_presence"),
        importance=.35,
        novelty=.9,
        future_relevance=.65,
        relationship_impact=.55,
        recurrence=.2,
    )
    return observation, tuple(resolutions)
