"""Model-aware helpers for NVIDIA's OpenAI-compatible chat endpoint.

Kimi model families expose different reasoning controls. Keep the payload
builder and preference validation independent from Tkinter and the main app.
"""
from __future__ import annotations

import json
import os
from typing import Any, Mapping, Optional


DEFAULT_NVIDIA_MODEL = "moonshotai/kimi-k3.1-pro"

NVIDIA_MODEL_LABEL_TO_ID = {
    "Kimi K3.1 Pro": "moonshotai/kimi-k3.1-pro",
    "Kimi K3": "moonshotai/kimi-k3",
    "Kimi K2.6": "moonshotai/kimi-k2.6",
    "Kimi K2.5": "moonshotai/kimi-k2.5",
}
NVIDIA_MODEL_ID_TO_LABEL = {
    model_id: label for label, model_id in NVIDIA_MODEL_LABEL_TO_ID.items()
}

_MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "moonshotai/kimi-k2.5": {
        "reasoning_kind": "thinking_toggle",
        "reasoning_modes": {
            "Мгновенный — без Thinking": "instant",
            "Thinking — с размышлением": "thinking",
        },
        "default_reasoning_mode": "thinking",
        "temperature_min": 0.0,
        "temperature_max": 2.0,
        "default_temperature": {"instant": 0.6, "thinking": 1.0},
        "supports_top_p": True,
        "default_top_p": 0.95,
        "max_tokens": 32768,
        "thinking_reserve": 8192,
    },
    "moonshotai/kimi-k2.6": {
        "reasoning_kind": "thinking_toggle",
        "reasoning_modes": {
            "Мгновенный — без Thinking": "instant",
            "Thinking — с размышлением": "thinking",
        },
        "default_reasoning_mode": "thinking",
        "temperature_min": 0.0,
        "temperature_max": 1.0,
        "default_temperature": {"instant": 0.6, "thinking": 1.0},
        "supports_top_p": True,
        "default_top_p": 0.95,
        "max_tokens": 65536,
        "thinking_reserve": 8192,
    },
    "moonshotai/kimi-k3": {
        "reasoning_kind": "effort",
        "reasoning_modes": {
            "Низкий": "low",
            "Высокий": "high",
            "Максимальный": "max",
        },
        "default_reasoning_mode": "max",
        "temperature_min": 0.0,
        "temperature_max": 1.0,
        "default_temperature": 1.0,
        "supports_top_p": False,
        "max_tokens": 65536,
        "reasoning_reserve": {"low": 2048, "high": 8192, "max": 16384},
    },
    "moonshotai/kimi-k3.1-pro": {
        "reasoning_kind": "effort",
        "reasoning_modes": {
            "Низкий": "low",
            "Средний": "medium",
            "Высокий": "high",
            "Максимальный": "max",
        },
        "default_reasoning_mode": "low",
        "temperature_min": 0.0,
        "temperature_max": 1.0,
        "default_temperature": 1.0,
        "supports_top_p": False,
        "max_tokens": 65536,
        "reasoning_reserve": {
            "low": 2048,
            "medium": 4096,
            "high": 8192,
            "max": 16384,
        },
    },
}


def get_model_profile(model: str) -> dict[str, Any]:
    """Return a shallow copy of a supported Kimi model's API profile."""
    model_id = str(model or DEFAULT_NVIDIA_MODEL).strip()
    try:
        return dict(_MODEL_PROFILES[model_id])
    except KeyError as exc:
        raise ValueError(f"Unsupported NVIDIA Kimi model: {model_id}") from exc


def get_reasoning_mode_choices(model: str) -> dict[str, str]:
    """Return the visible menu labels mapped to API mode values."""
    return dict(get_model_profile(model)["reasoning_modes"])


def get_reasoning_mode_label(model: str, mode: str) -> str:
    reverse = {
        value: label for label, value in get_reasoning_mode_choices(model).items()
    }
    normalized = normalize_reasoning_mode(model, mode)
    return reverse[normalized]


def get_default_reasoning_mode(model: str) -> str:
    return str(get_model_profile(model)["default_reasoning_mode"])


def normalize_reasoning_mode(model: str, mode: str) -> str:
    """Validate a saved/UI mode, including migration from old Nemotron values."""
    profile = get_model_profile(model)
    valid = set(profile["reasoning_modes"].values())
    value = str(mode or "").strip().lower()
    if value in valid:
        return value

    # Migrate old Nemotron modes to the closest Kimi equivalent.
    if profile["reasoning_kind"] == "thinking_toggle":
        if value in {"none", "instant", "off", "disabled"}:
            return "instant"
        if value in {"low", "medium", "high", "max", "thinking"}:
            return "thinking"
    else:
        if value in {"none", "instant", "off", "disabled"}:
            return "low"
        if value == "medium" and "medium" not in valid:
            return "low"

    return get_default_reasoning_mode(model)


def get_default_temperature(model: str, reasoning_mode: Optional[str] = None) -> float:
    profile = get_model_profile(model)
    configured = profile["default_temperature"]
    if isinstance(configured, Mapping):
        mode = normalize_reasoning_mode(model, reasoning_mode or "")
        return float(configured[mode])
    return float(configured)


def get_temperature_bounds(model: str) -> tuple[float, float]:
    profile = get_model_profile(model)
    return (
        float(profile["temperature_min"]),
        float(profile["temperature_max"]),
    )


def get_reasoning_mode_description(model: str) -> str:
    profile = get_model_profile(model)
    if profile["reasoning_kind"] == "thinking_toggle":
        return (
            "Instant отключает внутреннее Thinking. Thinking включает "
            "размышление модели; reasoning-токены входят в общий max_tokens."
        )
    if model == "moonshotai/kimi-k3":
        return (
            "Kimi K3 поддерживает уровни low, high и max. Чем выше уровень, "
            "тем больше времени и токенов может потребоваться на рассуждение."
        )
    return (
        "Kimi K3.1 Pro поддерживает уровни low, medium, high и max. "
        "Более высокий уровень может увеличить время ответа и расход токенов."
    )


def _read_json(path: Optional[str]) -> dict[str, Any]:
    if not path:
        return {}
    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def load_nvidia_chat_settings(
    path: str,
    legacy_reasoning_path: Optional[str] = None,
) -> dict[str, str]:
    """Load model/mode preferences and migrate an older reasoning_mode.json."""
    data = _read_json(path)
    model = str(data.get("model") or DEFAULT_NVIDIA_MODEL).strip()
    if model not in _MODEL_PROFILES:
        model = DEFAULT_NVIDIA_MODEL

    mode = data.get("reasoning_mode")
    if mode is None and not data:
        legacy = _read_json(legacy_reasoning_path)
        mode = legacy.get("effort", get_default_reasoning_mode(model))
    if mode is None:
        mode = get_default_reasoning_mode(model)

    return {
        "model": model,
        "reasoning_mode": normalize_reasoning_mode(model, str(mode)),
    }


def save_nvidia_chat_settings(
    path: str,
    model: str,
    reasoning_mode: str,
) -> None:
    """Atomically persist validated NVIDIA model and reasoning preferences."""
    model_id = str(model or "").strip()
    if model_id not in _MODEL_PROFILES:
        raise ValueError(f"Unsupported NVIDIA Kimi model: {model_id}")
    mode = normalize_reasoning_mode(model_id, reasoning_mode)
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    temporary = path + ".tmp"
    try:
        with open(temporary, "w", encoding="utf-8") as file:
            json.dump(
                {"model": model_id, "reasoning_mode": mode},
                file,
                ensure_ascii=False,
                indent=2,
            )
            file.write("\n")
        os.replace(temporary, path)
    finally:
        try:
            if os.path.exists(temporary):
                os.remove(temporary)
        except OSError:
            pass


def _requested_max_tokens(options: Optional[Mapping[str, Any]]) -> int:
    if not options:
        return 4096
    if options.get("max_tokens") is not None:
        return max(512, int(options["max_tokens"]))
    if options.get("num_predict") is not None:
        # Keep a small completion cushion over the visible output target.
        return max(512, int(options["num_predict"]) + 512)
    return 4096


def build_nvidia_chat_payload(
    model: str,
    messages: list[dict[str, Any]],
    options: Optional[Mapping[str, Any]] = None,
    reasoning_mode: Optional[str] = None,
) -> dict[str, Any]:
    """Build a model-specific NVIDIA chat request without unsupported fields.

    K2.5/K2.6 use chat_template_kwargs.thinking. K3 uses reasoning_effort
    low/high/max. K3.1 Pro supports low/medium/high/max. No reasoning_budget
    field is sent: these hosted Kimi endpoints do not document it.
    """
    model_id = str(model or DEFAULT_NVIDIA_MODEL).strip()
    profile = get_model_profile(model_id)
    mode = normalize_reasoning_mode(
        model_id,
        reasoning_mode or get_default_reasoning_mode(model_id),
    )
    opts = options or {}

    temperature = float(
        opts.get("temperature", get_default_temperature(model_id, mode))
    )
    temperature = min(
        float(profile["temperature_max"]),
        max(float(profile["temperature_min"]), temperature),
    )

    payload: dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "stream": False,
        "temperature": temperature,
    }

    requested_tokens = _requested_max_tokens(opts)
    if profile["reasoning_kind"] == "thinking_toggle":
        thinking_enabled = mode == "thinking"
        payload["chat_template_kwargs"] = {"thinking": thinking_enabled}
        reserve = int(profile["thinking_reserve"]) if thinking_enabled else 0
    else:
        payload["reasoning_effort"] = mode
        reserve = int(profile["reasoning_reserve"].get(mode, 0))

    # Reasoning is generated inside max_tokens on these endpoints. Reserve
    # room for it so the visible answer is not starved by the reasoning trace.
    payload["max_tokens"] = min(
        int(profile["max_tokens"]),
        requested_tokens + reserve,
    )

    if profile["supports_top_p"]:
        top_p = float(opts.get("top_p", profile["default_top_p"]))
        payload["top_p"] = min(1.0, max(0.0, top_p))

    return payload
