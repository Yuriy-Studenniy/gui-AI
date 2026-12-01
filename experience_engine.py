"""Controlled conversion of normalized observations into personal experience.

The engine is deliberately provider-agnostic: the application supplies a
reviewer (normally V through the configured model). Without a reviewer there
is no automatic promotion from an observation to a personal memory.
"""
from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

from personal_memory_store import EVENT_SOURCES, MEMORY_TYPES, RELATIONSHIP_DIMENSIONS, PersonalMemoryStore, _score


EXCLUDED_CONTEXT_FLAGS = frozenset({"test", "roleplay", "hypothetical", "quoted"})


@dataclass(frozen=True)
class ExperienceObservation:
    event_type: str
    summary: str
    source_type: str
    source_ref: str = ""
    confidence: float = 1.0
    observed_at: str = ""
    event_id: str = ""
    details: Mapping[str, Any] = field(default_factory=dict)
    entities: tuple[str | Mapping[str, str], ...] = ()
    tags: tuple[str, ...] = ()
    context_flags: tuple[str, ...] = ()
    importance: float = 0.0
    novelty: float = 0.0
    future_relevance: float = 0.0
    relationship_impact: float = 0.0
    recurrence: float = 0.0
    explicit_capture: bool = False

    def signal_score(self) -> float:
        """A conservative prefilter; V's reviewer makes the actual keep decision."""
        values = (
            (self.importance, .25), (self.novelty, .20),
            (self.future_relevance, .20), (self.relationship_impact, .25),
            (self.recurrence, .10),
        )
        return sum(_score(value, "experience signal") * weight for value, weight in values)


@dataclass(frozen=True)
class ExperienceReviewRequest:
    observation: ExperienceObservation
    related_events: tuple[Mapping[str, Any], ...]
    related_memories: tuple[Mapping[str, Any], ...]
    signal_score: float
    related_relationships: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class ExperienceJudgement:
    """Structured verdict returned by V/reviewer; it is never trusted blindly."""
    keep_event: bool = False
    create_memory: bool = False
    memory_type: str = ""
    title: str = ""
    summary: str = ""
    content: str = ""
    confidence: Optional[float] = None
    significance: float = 0.0
    tags: tuple[str, ...] = ()
    rationale: str = ""
    relationship_updates: tuple[Mapping[str, Any], ...] = ()


@dataclass(frozen=True)
class ExperienceProcessResult:
    status: str
    reason: str
    signal_score: float
    event: Optional[Mapping[str, Any]] = None
    memory: Optional[Mapping[str, Any]] = None
    related_event_count: int = 0
    relationship_updates: tuple[Mapping[str, Any], ...] = ()


class ExperienceEngine:
    """Coordinate evidence review and persistence without learning from all chat."""

    def __init__(
        self,
        store: PersonalMemoryStore,
        reviewer: Optional[Callable[[ExperienceReviewRequest], ExperienceJudgement | Mapping[str, Any] | None]] = None,
        *,
        review_threshold: float = 0.0,
        related_event_limit: int = 12,
    ) -> None:
        self.store = store
        self.reviewer = reviewer
        self.review_threshold = _score(review_threshold, "review_threshold")
        self.related_event_limit = max(1, min(int(related_event_limit), 50))

    @staticmethod
    def _normalise_judgement(
        raw: ExperienceJudgement | Mapping[str, Any] | None,
        observation: ExperienceObservation,
    ) -> Optional[ExperienceJudgement]:
        if raw is None:
            return None
        if isinstance(raw, ExperienceJudgement):
            decision = raw
        elif isinstance(raw, Mapping):
            decision = ExperienceJudgement(
                keep_event=raw.get("keep_event", False),
                create_memory=raw.get("create_memory", False),
                memory_type=str(raw.get("memory_type") or ""),
                title=str(raw.get("title") or ""),
                summary=str(raw.get("summary") or ""),
                content=str(raw.get("content") or ""),
                confidence=raw.get("confidence"),
                significance=raw.get("significance", 0.0),
                tags=tuple(raw.get("tags") or ()),
                rationale=str(raw.get("rationale") or ""),
                relationship_updates=tuple(raw.get("relationship_updates") or ()),
            )
        else:
            raise TypeError("Reviewer must return a judgement, mapping, or None")

        if not isinstance(decision.keep_event, bool) or not isinstance(decision.create_memory, bool):
            raise ValueError("keep_event and create_memory must be booleans")
        if decision.create_memory:
            if decision.memory_type not in MEMORY_TYPES:
                raise ValueError("Reviewer returned an unsupported memory_type")
            if not all(str(value or "").strip() for value in (decision.title, decision.summary, decision.content)):
                raise ValueError("A memory decision requires title, summary, and content")
            _score(decision.significance, "significance")
            if decision.confidence is not None:
                _score(decision.confidence, "confidence")
            if not isinstance(decision.tags, (tuple, list)):
                raise ValueError("Memory tags must be a sequence")

        if not isinstance(decision.relationship_updates, (tuple, list)):
            raise ValueError("relationship_updates must be an array")
        allowed_entities = set()
        for item in observation.entities:
            if isinstance(item, Mapping):
                allowed_entities.add(str(item.get("entity_id") or "").strip())
            else:
                allowed_entities.add(str(item or "").strip())
        for update in decision.relationship_updates:
            if not isinstance(update, Mapping):
                raise ValueError("Each relationship update must be an object")
            entity_id = str(update.get("entity_id") or "").strip()
            dimension = str(update.get("dimension") or "").strip().casefold()
            if not entity_id or entity_id not in allowed_entities:
                raise ValueError("Relationship update must target an entity in this observation")
            if dimension not in RELATIONSHIP_DIMENSIONS:
                raise ValueError("Unsupported relationship dimension")
            try:
                delta = float(update.get("delta"))
            except (TypeError, ValueError) as error:
                raise ValueError("Relationship delta must be a number") from error
            if not math.isfinite(delta) or not -0.2 <= delta <= 0.2:
                raise ValueError("Relationship delta must be finite and in [-0.2, 0.2]")
            if delta == 0:
                raise ValueError("Relationship delta must be non-zero")
            if dimension == "familiarity" and delta < 0:
                raise ValueError("Familiarity cannot decrease through an experience update")
            relationship_confidence = _score(update.get("confidence", 0.0), "relationship confidence")
            if relationship_confidence <= 0:
                raise ValueError("Relationship confidence must be greater than zero")
        return decision

    def process(self, observation: ExperienceObservation) -> ExperienceProcessResult:
        """Review one normalized event and persist only what the decision accepts.

        Adapters should send meaningful milestones/observations, not every input
        sample, frame, mouse movement, or visible chat line.
        """
        if not isinstance(observation, ExperienceObservation):
            raise TypeError("observation must be an ExperienceObservation")
        if not observation.event_type.strip() or not observation.summary.strip():
            raise ValueError("Observation event_type and summary are required")
        if observation.source_type not in EVENT_SOURCES:
            raise ValueError(f"Unsupported observation source: {observation.source_type}")
        observed_confidence = _score(observation.confidence, "observation confidence")
        signal = observation.signal_score()

        source_ids = []
        raw_source_ids = (observation.details or {}).get("source_event_ids", ())
        if isinstance(raw_source_ids, (list, tuple, set)):
            source_ids = list(dict.fromkeys(
                str(item).strip() for item in raw_source_ids if str(item).strip()
            ))
        processed_source_ids = self.store.get_processed_external_event_ids(source_ids)
        if source_ids and len(processed_source_ids) == len(source_ids):
            return ExperienceProcessResult(
                "duplicate_source_events", "all source events were already reviewed",
                signal
            )
        if processed_source_ids:
            return ExperienceProcessResult(
                "partially_processed_source_events",
                "the observation mixes already reviewed and new source events; rebuild the batch",
                signal
            )
        existing_observation_event = (
            self.store.get_event(observation.event_id)
            if observation.event_id else None
        )
        if existing_observation_event is not None and not source_ids:
            existing_memories = self.store.find_memories_by_source_event(
                observation.event_id, limit=1
            )
            if existing_memories:
                return ExperienceProcessResult(
                    "duplicate_memory", "this event already produced a curated memory",
                    signal, event=existing_observation_event,
                    memory=existing_memories[0],
                )
            return ExperienceProcessResult(
                "duplicate_event", "this observation event ID was already recorded", signal,
                event=existing_observation_event,
            )

        flags = {str(flag).strip().casefold() for flag in observation.context_flags}
        excluded = flags.intersection(EXCLUDED_CONTEXT_FLAGS)
        if excluded:
            return ExperienceProcessResult(
                "excluded_context", "context flagged as " + ", ".join(sorted(excluded)), signal
            )
        if signal < self.review_threshold and not observation.explicit_capture:
            return ExperienceProcessResult(
                "below_review_threshold", "insufficient event signals for review", signal
            )
        if self.reviewer is None:
            return ExperienceProcessResult(
                "review_required", "no V/reviewer callback is configured; nothing was persisted", signal
            )

        entity_ids = []
        for entity in observation.entities:
            if isinstance(entity, Mapping):
                entity_id = str(entity.get("entity_id") or "").strip()
            else:
                entity_id = str(entity or "").strip()
            if entity_id and entity_id not in entity_ids:
                entity_ids.append(entity_id)
        missing_entities = [entity_id for entity_id in entity_ids if self.store.get_entity(entity_id) is None]
        if missing_entities:
            return ExperienceProcessResult(
                "invalid_entity", "unknown entity reference(s): " + ", ".join(missing_entities),
                signal, related_event_count=0
            )
        related = self.store.list_events(entity_ids=entity_ids, limit=self.related_event_limit) if entity_ids else []
        if observation.event_id:
            related = [item for item in related if item.get("event_id") != observation.event_id]
        related_memories = self.store.list_memories(entity_ids=entity_ids, limit=self.related_event_limit) if entity_ids else []
        related_relationships = []
        for entity_id in entity_ids:
            entity = self.store.get_entity(entity_id)
            if entity and entity.get("entity_type") == "person":
                profile = self.store.get_relationship_profile(entity_id)
                if profile:
                    related_relationships.append(profile)
        request = ExperienceReviewRequest(
            observation, tuple(related), tuple(related_memories), signal,
            tuple(related_relationships)
        )
        try:
            raw_decision = self.reviewer(request)
            decision = self._normalise_judgement(raw_decision, observation)
        except Exception as error:
            return ExperienceProcessResult(
                "review_failed", f"reviewer error: {type(error).__name__}", signal, related_event_count=len(related)
            )
        if decision is None:
            return ExperienceProcessResult(
                "review_pending", "reviewer did not return a decision", signal,
                related_event_count=len(related)
            )
        if not decision.keep_event and not decision.create_memory and not decision.relationship_updates:
            if source_ids:
                self.store.mark_external_event_ids_processed(
                    source_ids, disposition="rejected_by_v",
                    source_ref=observation.source_ref,
                )
            return ExperienceProcessResult(
                "rejected_by_reviewer", decision.rationale or "V decided not to retain this experience",
                signal, related_event_count=len(related)
            )
        for update in decision.relationship_updates:
            entity = self.store.get_entity(str(update.get("entity_id") or ""))
            if entity is None or entity.get("entity_type") != "person":
                return ExperienceProcessResult(
                    "invalid_relationship_target",
                    "relationship updates are allowed only for known person entities",
                    signal, related_event_count=len(related)
                )

        event_id = observation.event_id or uuid.uuid4().hex
        event = self.store.record_event(
            observation.event_type, observation.summary,
            details=dict(observation.details or {}),
            source_type=observation.source_type, source_ref=observation.source_ref,
            confidence=observed_confidence, observed_at=observation.observed_at or None,
            event_id=event_id, entities=observation.entities,
            register_external_receipts=not bool(source_ids),
        )
        applied_relationships = []
        for update in decision.relationship_updates:
            applied_relationships.append(self.store.apply_relationship_update(
                str(update["entity_id"]),
                str(update["dimension"]),
                float(update["delta"]),
                confidence=float(update.get("confidence", 0.0)),
                source_event_id=event_id,
                rationale=str(update.get("rationale") or decision.rationale),
            ))
        if not decision.create_memory:
            status = "relationship_updated" if applied_relationships else "event_recorded"
            if source_ids:
                self.store.mark_external_event_ids_processed(
                    source_ids, disposition=status, source_ref=observation.source_ref,
                    experience_event_id=event_id,
                )
            return ExperienceProcessResult(
                status, decision.rationale or "event retained without a curated memory",
                signal, event=event, related_event_count=len(related),
                relationship_updates=tuple(applied_relationships)
            )

        memory_confidence = observed_confidence
        if decision.confidence is not None:
            memory_confidence = min(observed_confidence, _score(decision.confidence, "confidence"))
        # Stable ID makes retries idempotent for a given event/type/title.
        identity = f"{event_id}:{decision.memory_type}:{' '.join(decision.title.casefold().split())}"
        memory_id = uuid.uuid5(uuid.NAMESPACE_URL, "v-personal-experience:" + identity).hex
        existing = self.store.get_memory(memory_id)
        if existing is not None:
            if source_ids:
                self.store.mark_external_event_ids_processed(
                    source_ids, disposition="memory_exists", source_ref=observation.source_ref,
                    experience_event_id=event_id,
                )
            return ExperienceProcessResult(
                "duplicate_memory", "this event already produced the same curated memory",
                signal, event=event, memory=existing, related_event_count=len(related),
                relationship_updates=tuple(applied_relationships)
            )
        memory = self.store.create_memory(
            decision.memory_type, decision.title, decision.summary, decision.content,
            source_type="model_inference", source_ref=event_id,
            confidence=memory_confidence, significance=decision.significance,
            status="tentative", occurred_at=observation.observed_at or None,
            tags=(*observation.tags, *decision.tags),
            metadata={"review_rationale": decision.rationale, "signal_score": signal},
            entities=observation.entities, source_event_ids=[event_id], memory_id=memory_id,
        )
        if source_ids:
            self.store.mark_external_event_ids_processed(
                source_ids, disposition="memory_created", source_ref=observation.source_ref,
                experience_event_id=event_id,
            )
        return ExperienceProcessResult(
            "memory_created", decision.rationale or "V selected this experience for personal memory",
            signal, event=event, memory=memory, related_event_count=len(related),
            relationship_updates=tuple(applied_relationships)
        )
