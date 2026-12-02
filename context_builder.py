"""Shared context assembly for every conversational mode in V.

The builder is provider-agnostic: it does not call an LLM or read files. It
composes caller-provided identity, memory, relationships, dialogue and tools
under one layered cognitive/personality architecture.
"""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional

from prompt_architecture import render_prompt_architecture


class ContextBuilder:
    """Compose the same identity and cognitive layers for chat, voice and autonomy."""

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
        architecture_context: Optional[str] = None,
        behavioral_context: Optional[str] = None,
    ) -> list[dict[str, str]]:
        """Build messages without mutating caller data or changing tool protocols.

        Layer order: environment/tool protocol -> Character Core -> relationship ->
        explicit facts -> session continuity -> retrieved history/world state ->
        mode/tool notes -> shared layered identity/cognitive architecture.

        behavioral_context remains as a backwards-compatible override alias.
        """
        base = str(system_prompt or "").strip()
        if not base:
            raise ValueError("system_prompt must not be empty")
        if architecture_context is not None and behavioral_context is not None:
            raise ValueError("Pass architecture_context or behavioral_context, not both")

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

        architecture = architecture_context
        if architecture is None:
            architecture = behavioral_context
        if architecture is None:
            architecture = render_prompt_architecture()
        architecture = str(architecture or "").strip()
        if architecture:
            system_sections.append(architecture)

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
