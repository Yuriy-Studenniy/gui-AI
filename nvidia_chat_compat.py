"""Small, testable helpers for NVIDIA's OpenAI-compatible chat endpoint."""

from typing import Any, Mapping, Optional


def build_nvidia_chat_payload(
    model: str,
    messages: list[dict[str, Any]],
    options: Optional[Mapping[str, Any]] = None,
    reasoning_effort: str = "none",
) -> dict[str, Any]:
    """Build a chat request using documented Nemotron reasoning controls.

    NVIDIA documents reasoning_effort="none" for disabling reasoning.
    Avoid undocumented/conflicting chat-template keys: a 400 retry without
    the reasoning setting would silently restore the model's default thinking.
    """
    effort = str(reasoning_effort or "none").strip().lower()
    if effort not in {"none", "medium", "high"}:
        effort = "none"

    payload: dict[str, Any] = {
        "model": str(model),
        "messages": messages,
        "stream": False,
        "temperature": 1.0,
        "max_tokens": 2048,
        "top_p": 0.95,
        "reasoning_effort": effort,
    }
    if options:
        if "temperature" in options:
            payload["temperature"] = options["temperature"]
        if "top_p" in options:
            payload["top_p"] = options["top_p"]
        if "num_predict" in options:
            payload["max_tokens"] = max(512, int(options["num_predict"]) + 512)
        if "max_tokens" in options:
            payload["max_tokens"] = int(options["max_tokens"])

    # Reasoning tokens count toward max_tokens; reserve enough room for both
    # internal reasoning and the visible answer in medium/high modes.
    reasoning_budgets = {"medium": 4096, "high": 16384}
    if effort in reasoning_budgets:
        budget = reasoning_budgets[effort]
        payload["reasoning_budget"] = budget
        payload["max_tokens"] = min(32768, int(payload["max_tokens"]) + budget)

    return payload


def extract_nvidia_chat_result(
    response_data: Mapping[str, Any],
) -> tuple[str, str, Optional[str], Optional[int]]:
    """Extract visible content and diagnostic metadata from one chat response."""
    choices = response_data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        return "", "", None, None

    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, Mapping):
        message = {}

    content_value = message.get("content")
    reasoning_value = message.get("reasoning_content")
    content = content_value.strip() if isinstance(content_value, str) else ""
    reasoning = reasoning_value.strip() if isinstance(reasoning_value, str) else ""

    finish_value = choice.get("finish_reason")
    finish_reason = str(finish_value) if finish_value is not None else None

    usage = response_data.get("usage")
    completion_tokens: Optional[int] = None
    if isinstance(usage, Mapping):
        token_value = usage.get("completion_tokens")
        try:
            completion_tokens = int(token_value) if token_value is not None else None
        except (TypeError, ValueError):
            completion_tokens = None

    return content, reasoning, finish_reason, completion_tokens
