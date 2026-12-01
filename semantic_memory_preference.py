"""Persist the user's explicit opt-in for semantic memory search.

Only a boolean preference is stored here. API keys and memory content never
belong in this file.
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def load_semantic_memory_search_preference(path: str | os.PathLike) -> bool:
    """Load the opt-in flag; missing, malformed or unreadable files default off."""
    try:
        with Path(path).open("r", encoding="utf-8") as file:
            data = json.load(file)
        return isinstance(data, dict) and data.get("enabled") is True
    except (OSError, ValueError, TypeError):
        return False


def save_semantic_memory_search_preference(
    path: str | os.PathLike, enabled: bool
) -> None:
    """Atomically save only the explicit enabled/disabled boolean."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as file:
            json.dump({"enabled": bool(enabled)}, file, ensure_ascii=False)
            file.write("\n")
        os.replace(temporary, target)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
