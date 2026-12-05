"""Shared context assembly for every conversational mode in V."""
from __future__ import annotations
from typing import Any, Iterable, Mapping, Optional
from prompt_manager import compose_system_prompt

class ContextBuilder:
    """Compose the system message according to the editable prompt stack."""

    @staticmethod
    def build_user_content(user_text: str, *, vision_description: Optional[str] = None, search_context: Optional[str] = None, minecraft_context: Optional[str] = None) -> str:
        parts: list[str] = []
        vision = str(vision_description or "").strip()
        search = str(search_context or "").strip()
        minecraft = str(minecraft_context or "").strip()
        if vision: parts.append(f"Ты видишь экран: {vision}")
        if search: parts.append(f"Ты полезла в сеть и узнала:\n{search}")
        if minecraft: parts.append(minecraft)
        parts.append(str(user_text or ""))
        return "\n\n".join(parts)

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
        prompt_scope: str = "chat",
        prompt_config_path: Optional[str] = None,
    ) -> list[dict[str, str]]:
        """Build messages using the persisted order of system-prompt layers."""
        base = str(system_prompt or "").strip()
        if not base: raise ValueError("system_prompt must not be empty")
        if architecture_context is not None and behavioral_context is not None:
            raise ValueError("Pass architecture_context or behavioral_context, not both")
        architecture = architecture_context if architecture_context is not None else behavioral_context
        notes = []
        if additional_system_texts is not None:
            for section in additional_system_texts:
                value = str(section or "").strip()
                if value: notes.append(value)
        system_text = compose_system_prompt(
            base,
            {
                "character_core": character_context,
                "relationship": relationship_text,
                "persistent_memory": persistent_memory_text,
                "session_summary": session_summary,
                "retrieved_memories": retrieved_memories,
                "mode_notes": "\n\n".join(notes),
            },
            scope=prompt_scope,
            architecture_context=architecture,
            config_path=prompt_config_path,
        )
        messages: list[dict[str,str]] = [{"role":"system","content":system_text}]
        if recent_messages is not None:
            for item in recent_messages:
                if not isinstance(item,Mapping): continue
                role = str(item.get("role") or "").strip().lower()
                if role not in ("user","assistant"): continue
                content = str(item.get("content") or "")
                if content.strip(): messages.append({"role":role,"content":content})
        if user_prompt is not None:
            content = str(user_prompt)
            if content.strip(): messages.append({"role":"user","content":content})
        return messages
