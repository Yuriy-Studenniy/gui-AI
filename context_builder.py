"""Shared context assembly for every conversational mode in V.

The builder is provider-agnostic: it does not call an LLM, read files, or decide
what V should do. Callers supply the active persona, memory layers, dialogue,
retrieved evidence, mode-specific notes and current request.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional


class ContextBuilder:
    """Compose the same ordered context layers for chat, voice and autonomy."""

    @staticmethod
    def build_messages(
        system_prompt: str,
        *,
        character_context: Optional[str] = None,
        relationship_text: Optional[str] = None,
        persistent_memory_text: Optional[str] = None,
        session_summary: Optional[str] = None,
        retrieved_memories: Optional[str] = None,
        additional_system_texts: Optional[Iterable[str]] = None,
        recent_messages: Optional[Iterable[Mapping[str, Any]]] = None,
        user_prompt: Optional[str] = None,
    ) -> list[dict[str, str]]:
        """Build messages without mutating caller data or changing mode instructions.

        System-layer order: persona -> structured Character Core -> relationship ->
        explicit long-term facts -> session summary -> retrieved evidence ->
        mode/tool-specific notes.
        Recent visible dialogue follows, and the current request is always last.
        """
        base = str(system_prompt or "").strip()
        if not base:
            raise ValueError("system_prompt must not be empty")

        system_sections = [base]
        for section in (
            character_context,
            relationship_text,
            persistent_memory_text,
            session_summary,
            retrieved_memories,
        ):
            value = str(section or "").strip()
            if value:
                system_sections.append(value)

        if additional_system_texts is not None:
            for section in additional_system_texts:
                value = str(section or "").strip()
                if value:
                    system_sections.append(value)

        messages: list[dict[str, str]] = [{
            "role": "system",
            "content": "\n\n".join(system_sections),
        }]

        if recent_messages is not None:
            for item in recent_messages:
                if not isinstance(item, Mapping):
                    continue
                role = str(item.get("role") or "").strip().lower()
                if role not in ("user", "assistant"):
                    continue
                content = str(item.get("content") or "")
                if not content.strip():
                    continue
                messages.append({"role": role, "content": content})

        if user_prompt is not None:
            content = str(user_prompt)
            if content.strip():
                messages.append({"role": "user", "content": content})

        return messages
