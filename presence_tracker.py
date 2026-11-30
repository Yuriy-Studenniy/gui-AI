"""Small provider-agnostic tracker for observed participant presence."""
from __future__ import annotations

import threading
from typing import Iterable


def _normalise(value: object) -> str:
    return " ".join(str(value or "").casefold().split()).strip()


class PresenceTracker:
    """Emit arrivals once per absence-to-presence transition and namespace.

    Names are observations, not global identity keys. Namespace represents the
    environment in which a name was seen; cross-environment identity resolution
    is delegated to PersonalMemoryStore.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._present: dict[str, set[str]] = {}

    def update(self, namespace: str, names: Iterable[str]) -> list[str]:
        scope = _normalise(namespace)
        if not scope:
            raise ValueError("presence namespace is required")
        current_by_key: dict[str, str] = {}
        for raw in names or ():
            display = " ".join(str(raw or "").split()).strip()
            key = _normalise(display)
            if key and len(key) <= 80:
                current_by_key.setdefault(key, display[:80])
        current = set(current_by_key)
        with self._lock:
            previous = self._present.get(scope, set())
            arrivals = [current_by_key[key] for key in current_by_key if key not in previous]
            self._present[scope] = current
            return arrivals

    def reset(self, namespace: str | None = None) -> None:
        with self._lock:
            if namespace is None:
                self._present.clear()
            else:
                self._present.pop(_normalise(namespace), None)

    def snapshot(self, namespace: str) -> tuple[str, ...]:
        scope = _normalise(namespace)
        with self._lock:
            return tuple(sorted(self._present.get(scope, set())))
