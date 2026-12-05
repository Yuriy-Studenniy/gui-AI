"""Provider-neutral chat transport for NVIDIA NIM and Ollama."""
from __future__ import annotations
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping
import requests
from nvidia_chat_compat import build_nvidia_chat_payload

DEFAULT_MODEL_SETTINGS: dict[str, Any] = {
    "provider": "nvidia",
    "nvidia_base_url": "https://integrate.api.nvidia.com/v1/chat/completions",
    "nvidia_model": "nvidia/nemotron-3-ultra-550b-a55b",
    "nvidia_api_key": "",
    "nvidia_reasoning_effort": True,
    "ollama_base_url": "http://localhost:11434",
    "ollama_model": "lukey03/Qwen3.5-9B-abliterated:latest",
    "ollama_keep_alive": "10m",
}
OLLAMA_OPTION_KEYS = {
    "temperature", "top_p", "top_k", "repeat_penalty", "num_ctx",
    "num_batch", "num_gpu", "num_keep", "num_predict", "seed", "stop",
}

def model_settings_path() -> Path:
    return Path(__file__).resolve().with_name("model_settings.json")

def normalize_model_settings(value: Mapping[str, Any] | None) -> dict[str, Any]:
    settings = dict(DEFAULT_MODEL_SETTINGS)
    if isinstance(value, Mapping):
        for key in DEFAULT_MODEL_SETTINGS:
            if value.get(key) is not None:
                settings[key] = value[key]
    provider = str(settings.get("provider") or "nvidia").strip().lower()
    settings["provider"] = provider if provider in {"nvidia", "ollama"} else "nvidia"
    for key in ("nvidia_base_url", "nvidia_model", "ollama_base_url", "ollama_model"):
        settings[key] = str(settings.get(key) or DEFAULT_MODEL_SETTINGS[key]).strip()
    settings["nvidia_api_key"] = str(settings.get("nvidia_api_key") or "").strip()
    settings["nvidia_reasoning_effort"] = bool(settings.get("nvidia_reasoning_effort", True))
    settings["ollama_keep_alive"] = str(settings.get("ollama_keep_alive") or "10m").strip()
    return settings

def load_model_settings(path: str | os.PathLike[str] | None = None, *, legacy_api_key: str = "") -> dict[str, Any]:
    target = Path(path) if path is not None else model_settings_path()
    stored = None
    try:
        with target.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if isinstance(data, dict):
            stored = data
    except (OSError, ValueError, TypeError):
        pass
    settings = normalize_model_settings(stored)
    env_key = os.environ.get("NVIDIA_API_KEY", "").strip()
    legacy = str(legacy_api_key or "").strip()
    if env_key:
        settings["nvidia_api_key"] = env_key
    elif not settings["nvidia_api_key"] and legacy.casefold() not in {
        "", "нет", "none", "null", "your_api_key", "your-nvidia-api-key"
    }:
        settings["nvidia_api_key"] = legacy
    return settings

def save_model_settings(value: Mapping[str, Any], path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    settings = normalize_model_settings(value)
    target = Path(path) if path is not None else model_settings_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as file:
            json.dump(settings, file, ensure_ascii=False, indent=2)
            file.write("\n")
        os.replace(temporary, target)
    finally:
        try:
            if os.path.exists(temporary):
                os.remove(temporary)
        except OSError:
            pass
    return settings

def _ollama_url(base_url: str, endpoint: str) -> str:
    base = str(base_url or "").strip().rstrip("/")
    if not base:
        raise ValueError("Не задан адрес сервера Ollama.")
    suffix = "/" + endpoint.strip("/")
    if base.endswith(suffix):
        return base
    if base.endswith("/api"):
        return base + suffix
    return base + "/api" + suffix

def build_ollama_chat_payload(model: str, messages: list[dict[str, Any]], options: Mapping[str, Any] | None = None, *, keep_alive: str = "10m") -> dict[str, Any]:
    model_name = str(model or "").strip()
    if not model_name:
        raise ValueError("Не выбрана модель Ollama.")
    supported = {}
    if isinstance(options, Mapping):
        supported = {key: value for key, value in options.items() if key in OLLAMA_OPTION_KEYS and value is not None}
    return {
        "model": model_name,
        "messages": [dict(message) for message in messages],
        "stream": False,
        "keep_alive": str(keep_alive or "10m"),
        "options": supported,
    }

def extract_ollama_content(payload: Mapping[str, Any]) -> str:
    message = payload.get("message")
    if not isinstance(message, Mapping):
        return ""
    content = message.get("content")
    return content.strip() if isinstance(content, str) else ""

def list_ollama_models(base_url: str | None = None, *, timeout: float = 4.0) -> list[str]:
    settings = load_model_settings()
    response = requests.get(_ollama_url(base_url or settings["ollama_base_url"], "tags"), timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    items = payload.get("models", []) if isinstance(payload, dict) else []
    names = []
    for item in items:
        if isinstance(item, Mapping):
            name = str(item.get("name") or item.get("model") or "").strip()
            if name and name not in names:
                names.append(name)
    return sorted(names, key=str.casefold)

def build_openai_compatible_payload(model: str, messages: list[dict[str, Any]], options: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Build a plain Chat Completions payload without Nemotron-only fields."""
    payload: dict[str, Any] = {
        "model": str(model), "messages": [dict(message) for message in messages],
        "stream": False, "temperature": 1.0, "max_tokens": 2048, "top_p": 0.95,
    }
    if isinstance(options, Mapping):
        if "temperature" in options:
            payload["temperature"] = options["temperature"]
        if "top_p" in options:
            payload["top_p"] = options["top_p"]
        if "num_predict" in options:
            payload["max_tokens"] = max(512, int(options["num_predict"]) + 512)
        if "max_tokens" in options:
            payload["max_tokens"] = int(options["max_tokens"])
    return payload


def _call_nvidia(messages, options, timeout, reasoning_effort, settings) -> str:
    model = str(settings.get("nvidia_model") or "").strip()
    url = str(settings.get("nvidia_base_url") or "").strip()
    api_key = str(settings.get("nvidia_api_key") or "").strip()
    if not api_key or api_key.casefold() in {"нет", "none", "null", "your_api_key"}:
        raise ValueError("Не задан NVIDIA API key. Укажи его в настройках модели.")
    if not model or not url:
        raise ValueError("Не указаны модель или endpoint NVIDIA.")
    if settings.get("nvidia_reasoning_effort", True):
        payload = build_nvidia_chat_payload(model, messages, options, reasoning_effort=reasoning_effort)
    else:
        payload = build_openai_compatible_payload(model, messages, options)
    for attempt in range(3):
        response = requests.post(
            url, json=payload,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            timeout=timeout,
        )
        if response.status_code == 429 and attempt < 2:
            time.sleep(5 * (attempt + 1))
            continue
        response.raise_for_status()
        body = response.json()
        choices = body.get("choices") if isinstance(body, dict) else None
        if not choices:
            raise RuntimeError("NVIDIA NIM вернула ответ без choices.")
        message = choices[0].get("message") or {}
        content = str(message.get("content") or "").strip()
        reasoning = str(message.get("reasoning_content") or "").strip()
        if not content and reasoning:
            raise RuntimeError("NVIDIA потратила лимит ответа на reasoning и не вернула текст.")
        return content
    raise RuntimeError("NVIDIA NIM: превышен лимит запросов (HTTP 429).")

def _call_ollama(messages, options, timeout, settings) -> str:
    payload = build_ollama_chat_payload(
        str(settings.get("ollama_model") or ""), messages, options,
        keep_alive=str(settings.get("ollama_keep_alive") or "10m"),
    )
    response = requests.post(
        _ollama_url(str(settings.get("ollama_base_url") or ""), "chat"),
        json=payload, headers={"Content-Type": "application/json"}, timeout=timeout,
    )
    response.raise_for_status()
    content = extract_ollama_content(response.json())
    if not content:
        raise RuntimeError("Ollama вернула пустой ответ.")
    return content

def call_model(messages: list[dict[str, Any]], options: Mapping[str, Any] | None = None, timeout: float = 120, reasoning_effort: str = "none", *, settings: Mapping[str, Any] | None = None) -> str:
    config = normalize_model_settings(settings) if settings is not None else load_model_settings()
    if config["provider"] == "ollama":
        return _call_ollama(messages, options, timeout, config)
    effort = str(reasoning_effort or "none").strip().lower()
    if effort not in {"none", "medium", "high"}:
        effort = "none"
    return _call_nvidia(messages, options, timeout, effort, config)

def test_model_connection(settings: Mapping[str, Any] | None = None, *, timeout: float = 6.0) -> tuple[bool, str]:
    config = normalize_model_settings(settings) if settings is not None else load_model_settings()
    try:
        if config["provider"] == "ollama":
            models = list_ollama_models(config["ollama_base_url"], timeout=timeout)
            if not models:
                return False, "Ollama отвечает, но список локальных моделей пуст."
            selected = config["ollama_model"]
            if selected not in models:
                return False, f"Ollama доступна, но модель {selected!r} не найдена."
            return True, f"Ollama доступна; найдена модель {selected}."
        answer = _call_nvidia(
            [{"role": "user", "content": "Reply with OK."}],
            {"temperature": 0.0, "num_predict": 8}, timeout, "none", config,
        )
        return bool(answer), "NVIDIA NIM подключена." if answer else "NVIDIA вернула пустой ответ."
    except Exception as error:
        return False, f"{type(error).__name__}: {str(error)[:220]}"
