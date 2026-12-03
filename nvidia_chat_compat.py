"""NVIDIA NIM request helpers for the single Kimi K3.1 Pro target."""
from __future__ import annotations

import json
import os
from typing import Any, Mapping, Optional


NVIDIA_MODEL = "moonshotai/kimi-k3.1-pro"

# NVIDIA's model-specific API reference documents these three values.
REASONING_EFFORT_LABEL_TO_VALUE = {
    "Низкий — быстрые рассуждения": "low",
    "Высокий — глубокие рассуждения": "high",
    "Максимальный — полное размышление": "max",
}
REASONING_EFFORT_VALUE_TO_LABEL = {
    value: label for label, value in REASONING_EFFORT_LABEL_TO_VALUE.items()
}
SUPPORTED_REASONING_EFFORTS = frozenset(REASONING_EFFORT_VALUE_TO_LABEL)
DEFAULT_REASONING_EFFORT = "low"
MAX_OUTPUT_TOKENS = 65536


def normalize_reasoning_effort(value: Optional[str]) -> str:
    """Validate Kimi K3.1 Pro's supported effort values; migrate old settings."""
    effort = str(value or "").strip().lower()
    if effort in SUPPORTED_REASONING_EFFORTS:
        return effort

    # Old Nemotron preferences: 'none' and 'medium' have no Kimi equivalent.
    # Map them to Kimi's lowest supported effort; reasoning cannot be disabled.
    if effort in {"none", "off", "disabled", "medium", ""}:
        return DEFAULT_REASONING_EFFORT
    return DEFAULT_REASONING_EFFORT


def build_nvidia_chat_payload(
    messages: list[dict[str, Any]],
    options: Optional[Mapping[str, Any]] = None,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
) -> dict[str, Any]:
    """Build the documented NVIDIA Kimi K3.1 Pro chat-completions payload.

    This model accepts temperature in [0, 1] and reasoning_effort low/high/max.
    NVIDIA's model-specific reference says other sampling parameters such as
    top_p are fixed and not exposed. Do not send Nemotron-only reasoning_budget.
    """
    opts = options or {}
    temperature = float(opts.get("temperature", 1.0))
    temperature = min(1.0, max(0.0, temperature))

    requested_tokens = opts.get("max_tokens")
    if requested_tokens is None:
        requested_tokens = opts.get("num_predict", 16384)
    max_tokens = min(MAX_OUTPUT_TOKENS, max(1, int(requested_tokens)))

    return {
        "model": NVIDIA_MODEL,
        "messages": messages,
        "stream": False,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning_effort": normalize_reasoning_effort(reasoning_effort),
    }


def load_reasoning_effort_preference(
    path: str,
    legacy_path: Optional[str] = None,
) -> str:
    """Load Kimi effort setting; migrate the previous reasoning_mode.json."""
    data: dict[str, Any] = {}
    try:
        with open(path, "r", encoding="utf-8") as file:
            loaded = json.load(file)
        if isinstance(loaded, dict):
            data = loaded
    except (OSError, ValueError, TypeError):
        pass

    value = data.get("reasoning_effort")
    if value is None and legacy_path:
        try:
            with open(legacy_path, "r", encoding="utf-8") as file:
                legacy = json.load(file)
            if isinstance(legacy, dict):
                value = legacy.get("effort")
        except (OSError, ValueError, TypeError):
            pass
    return normalize_reasoning_effort(value)


def save_reasoning_effort_preference(path: str, effort: str) -> None:
    """Atomically persist one validated Kimi reasoning effort."""
    value = str(effort or "").strip().lower()
    if value not in SUPPORTED_REASONING_EFFORTS:
        raise ValueError(f"Unsupported Kimi reasoning effort: {effort}")

    temporary = path + ".tmp"
    try:
        with open(temporary, "w", encoding="utf-8") as file:
            json.dump({"reasoning_effort": value}, file, ensure_ascii=False, indent=2)
            file.write("\n")
        os.replace(temporary, path)
    finally:
        try:
            if os.path.exists(temporary):
                os.remove(temporary)
        except OSError:
            pass
