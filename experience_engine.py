"""Controlled conversion of normalized observations into personal experience.

The engine is deliberately provider-agnostic: the application supplies a
reviewer (normally V through the configured model). Without a reviewer there
is no automatic promotion from an observation to a personal memory.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

from personal_memory_store import EVENT_SOURCES, MEMORY_TYPES, PersonalMemoryStore, _score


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


@dataclass(frozen=True)
class ExperienceProcessResult:
    status: str
    reason: str
    signal_score: float
    event: Optional[Mapping[str, Any]] = None
    memory: Optional[Mapping[str, Any]] = None
    related_event_count: int = 0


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
        related_memories = self.store.list_memories(entity_ids=entity_ids, limit=self.related_event_limit) if entity_ids else []
        request = ExperienceReviewRequest(observation, tuple(related), tuple(related_memories), signal)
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
        if not decision.keep_event and not decision.create_memory:
            return ExperienceProcessResult(
                "rejected_by_reviewer", decision.rationale or "V decided not to retain this experience",
                signal, related_event_count=len(related)
            )

        event_id = observation.event_id or uuid.uuid4().hex
        event = self.store.record_event(
            observation.event_type, observation.summary,
            details=dict(observation.details or {}),
            source_type=observation.source_type, source_ref=observation.source_ref,
            confidence=observed_confidence, observed_at=observation.observed_at or None,
            event_id=event_id, entities=observation.entities,
        )
        if not decision.create_memory:
            return ExperienceProcessResult(
                "event_recorded", decision.rationale or "event retained without a curated memory",
                signal, event=event, related_event_count=len(related)
            )

        memory_confidence = observed_confidence
        if decision.confidence is not None:
            memory_confidence = min(observed_confidence, _score(decision.confidence, "confidence"))
        # Stable ID makes retries idempotent for a given event/type/title.
        identity = f"{event_id}:{decision.memory_type}:{' '.join(decision.title.casefold().split())}"
        memory_id = uuid.uuid5(uuid.NAMESPACE_URL, "v-personal-experience:" + identity).hex
        existing = self.store.get_memory(memory_id)
        if existing is not None:
            return ExperienceProcessResult(
                "duplicate_memory", "this event already produced the same curated memory",
                signal, event=event, memory=existing, related_event_count=len(related)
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
        return ExperienceProcessResult(
            "memory_created", decision.rationale or "V selected this experience for personal memory",
            signal, event=event, memory=memory, related_event_count=len(related)
        )
