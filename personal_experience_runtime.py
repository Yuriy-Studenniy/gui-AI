"""Lazy, read-through runtime adapter for PersonalMemoryStore.

Constructing this object never creates a database. The store is opened only
after the explicitly configured database file already exists.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

from experience_engine import ExperienceEngine, ExperienceObservation, ExperienceProcessResult
from memory_activation import ActivationContext, MemoryActivation, MemoryActivationResult
from memory_embeddings import MemoryEmbeddingService, NvidiaNimEmbeddingProvider
from personal_memory_store import PersonalMemoryStore
from world_state import WorldState


class PersonalExperienceRuntime:
    """Expose persistent-memory activation without changing application startup.

    A missing database is treated as "memory not configured yet". This allows
    the GUI to call activation on every context build without silently creating
    an empty SQLite database or enabling permanent capture.
    """

    def __init__(
        self,
        database_path: str | Path,
        *,
        semantic_search_enabled: bool = False,
        embedding_api_key: str = "",
    ) -> None:
        raw = str(database_path or "").strip()
        if not raw:
            raise ValueError("database_path must be explicit")
        self.database_path = Path(raw).expanduser()
        self._lock = threading.RLock()
        self._store: Optional[PersonalMemoryStore] = None
        self._activation: Optional[MemoryActivation] = None
        self._disabled = False
        # The desktop app passes the existing NVIDIA_API_KEY value here.
        # Neither the key nor the enabled flag is written to the memory database.
        self._semantic_search_enabled = bool(semantic_search_enabled)
        self._embedding_api_key = str(embedding_api_key or "").strip()

    @staticmethod
    def _has_usable_embedding_key(api_key: str) -> bool:
        value = str(api_key or "").strip()
        return bool(value and value.casefold() not in {"нет", "none", "null", "your_api_key"})

    def _new_activation(self, store: PersonalMemoryStore) -> MemoryActivation:
        provider = None
        if self._semantic_search_enabled and self._has_usable_embedding_key(self._embedding_api_key):
            provider = NvidiaNimEmbeddingProvider(api_key=self._embedding_api_key)
        service = MemoryEmbeddingService(provider) if provider is not None else None
        return MemoryActivation(store, embedding_service=service)

    def configure_semantic_search(self, *, enabled: bool, api_key: str) -> str:
        """Switch semantic memory search on/off using the app's existing NVIDIA key.

        Returns 'enabled', 'disabled' or 'missing_api_key'. Rebuilding the
        activation object applies the change to an already-open memory store.
        """
        with self._lock:
            self._semantic_search_enabled = bool(enabled)
            self._embedding_api_key = str(api_key or "").strip()
            if self._store is not None:
                self._activation = self._new_activation(self._store)

            if not self._semantic_search_enabled:
                return "disabled"
            if not self._has_usable_embedding_key(self._embedding_api_key):
                return "missing_api_key"
            return "enabled"

    @property
    def configured(self) -> bool:
        return self.database_path.is_file()

    def _get_activation(self) -> Optional[MemoryActivation]:
        with self._lock:
            if self._disabled:
                return None
            if self._activation is not None:
                return self._activation
            # A missing file is not an invitation to initialise persistent storage.
            if not self.database_path.is_file():
                return None
            try:
                store = PersonalMemoryStore(self.database_path)
                activation = self._new_activation(store)
            except Exception:
                self._disabled = True
                return None
            self._store = store
            self._activation = activation
            return activation

    def resolve_entity_alias(self, alias: str, *, namespace: Optional[str] = None) -> dict:
        """Resolve an observed name only when a configured database exists."""
        activation = self._get_activation()
        if activation is None or self._store is None:
            return {"status": "unknown", "query": str(alias or ""), "candidates": []}
        try:
            return self._store.resolve_entity_alias(alias, namespace=namespace)
        except Exception:
            return {"status": "unknown", "query": str(alias or ""), "candidates": []}

    def get_processed_external_event_ids(self, source_event_ids) -> set[str]:
        """Return source IDs already reviewed/recorded without creating a database."""
        with self._lock:
            if self._disabled:
                return set()
            if self._store is None:
                if not self.database_path.is_file():
                    return set()
                self._store = PersonalMemoryStore(self.database_path)
                self._activation = self._new_activation(self._store)
            store = self._store
        return store.get_processed_external_event_ids(source_event_ids)

    def activate(self, context: ActivationContext) -> Optional[MemoryActivationResult]:
        activation = self._get_activation()
        if activation is None:
            return None
        try:
            result = activation.activate(context)
        except Exception:
            # A memory backend failure must never break ordinary chat/voice/game.
            return None
        if not result.memories and not result.identity_resolutions:
            return None
        return result

    def activate_text(self, text: str, *, namespace: str = "",
                      max_results: int = 6) -> Optional[MemoryActivationResult]:
        query = str(text or "").strip()
        if not query:
            return None
        context = ActivationContext.from_values(
            text=query[:1800], source_namespace=namespace, max_results=max_results
        )
        return self.activate(context)

    def register_entity(self, entity_type: str, canonical_name: str, **kwargs):
        """Explicitly create a persistent person/game/place identity when needed."""
        with self._lock:
            if self._disabled:
                raise RuntimeError("Personal experience runtime is disabled after a storage error")
            if self._store is None:
                self._store = PersonalMemoryStore(self.database_path)
                self._activation = self._new_activation(self._store)
            store = self._store
        return store.register_entity(entity_type, canonical_name, **kwargs)

    def queue_pending_identity_confirmation(
        self, entity_id: str, observed_alias: str, **kwargs
    ) -> dict:
        with self._lock:
            if self._disabled:
                raise RuntimeError("Personal experience runtime is disabled after a storage error")
            if self._store is None:
                if not self.database_path.is_file():
                    raise RuntimeError("Cannot queue identity clarification before a person entity exists")
                self._store = PersonalMemoryStore(self.database_path)
                self._activation = self._new_activation(self._store)
            store = self._store
        return store.queue_pending_identity_confirmation(entity_id, observed_alias, **kwargs)

    def mark_identity_question_asked(
        self, entity_id: str, observed_alias: str, *, namespace: str = ""
    ) -> bool:
        with self._lock:
            if self._disabled or self._store is None:
                if not self.database_path.is_file():
                    return False
                self._store = PersonalMemoryStore(self.database_path)
                self._activation = self._new_activation(self._store)
            store = self._store
        return store.mark_identity_question_asked(entity_id, observed_alias, namespace=namespace)

    def list_pending_identity_confirmations(self, *, limit: int = 5) -> list[dict]:
        with self._lock:
            if self._disabled or self._store is None:
                if not self.database_path.is_file():
                    return []
                self._store = PersonalMemoryStore(self.database_path)
                self._activation = self._new_activation(self._store)
            store = self._store
        return store.list_pending_identity_confirmations(limit=limit)

    def confirm_pending_identity(self, pending_id: str, canonical_name: str, **kwargs) -> dict:
        with self._lock:
            if self._disabled:
                raise RuntimeError("Personal experience runtime is disabled after a storage error")
            if self._store is None:
                if not self.database_path.is_file():
                    raise RuntimeError("No persistent identity records exist")
                self._store = PersonalMemoryStore(self.database_path)
                self._activation = self._new_activation(self._store)
            store = self._store
        return store.confirm_pending_identity(pending_id, canonical_name, **kwargs)

    def dismiss_pending_identity_confirmation(self, pending_id: str, *, reason: str = "") -> bool:
        with self._lock:
            if self._disabled:
                raise RuntimeError("Personal experience runtime is disabled after a storage error")
            if self._store is None:
                if not self.database_path.is_file():
                    return False
                self._store = PersonalMemoryStore(self.database_path)
                self._activation = self._new_activation(self._store)
            store = self._store
        return store.dismiss_pending_identity_confirmation(pending_id, reason=reason)

    def confirm_entity_identity(self, entity_id: str, canonical_name: str, **kwargs):
        """Apply an explicit, provenance-bearing identity confirmation."""
        with self._lock:
            if self._disabled:
                raise RuntimeError("Personal experience runtime is disabled after a storage error")
            if self._store is None:
                if not self.database_path.is_file():
                    raise RuntimeError("Cannot confirm identity before a person entity exists")
                self._store = PersonalMemoryStore(self.database_path)
                self._activation = self._new_activation(self._store)
            store = self._store
        return store.confirm_entity_identity(entity_id, canonical_name, **kwargs)

    def add_entity_alias(self, entity_id: str, alias: str, **kwargs) -> bool:
        """Explicitly attach another verified name/nickname to an existing entity."""
        with self._lock:
            if self._disabled:
                raise RuntimeError("Personal experience runtime is disabled after a storage error")
            if self._store is None:
                if not self.database_path.is_file():
                    raise RuntimeError("Cannot add an alias before an entity/database exists")
                self._store = PersonalMemoryStore(self.database_path)
                self._activation = self._new_activation(self._store)
            store = self._store
        return store.add_entity_alias(entity_id, alias, **kwargs)

    def find_memories_by_source_event(self, event_id: str, *, limit: int = 20) -> list[dict]:
        with self._lock:
            if self._disabled or self._store is None:
                if not self.database_path.is_file():
                    return []
                self._store = PersonalMemoryStore(self.database_path)
                self._activation = self._new_activation(self._store)
            store = self._store
        return store.find_memories_by_source_event(event_id, limit=limit)

    def process_observation(self, observation: ExperienceObservation, *, reviewer) -> ExperienceProcessResult:
        """Explicitly persist an observation after review.

        This is the only runtime operation that may create the configured DB.
        Callers must provide V's reviewer; no unreviewed automatic write path exists.
        """
        if not callable(reviewer):
            raise ValueError("A reviewer callback is required for experience persistence")
        with self._lock:
            if self._disabled:
                raise RuntimeError("Personal experience runtime is disabled after a storage error")
            if self._store is None:
                # The DB file is created only after this explicit write request.
                store = PersonalMemoryStore(self.database_path)
                self._store = store
                self._activation = self._new_activation(store)
            store = self._store
        return ExperienceEngine(store, reviewer).process(observation)

    def render_world_state(self, *, max_chars: int = 1600) -> str:
        """Render a bounded read-only state view without creating a missing DB."""
        activation = self._get_activation()
        if activation is None or self._store is None:
            return ""
        try:
            return WorldState(self._store).build().render_context(max_chars=max_chars)
        except Exception:
            # World State is optional context and must never break ordinary chat.
            return ""

    def close(self) -> None:
        with self._lock:
            if self._store is not None:
                self._store.close()
            self._store = None
            self._activation = None
            self._disabled = True
