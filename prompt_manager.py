"""Editable system-prompt layers with permanently pinned identity foundations."""
from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_MAIN_PROMPT = """Рабочие правила основного приложения.

Говори естественным русским. Инструменты доступны в обычном диалоге и являются частью твоего рабочего пространства: используй их для задач пользователя и для собственных осмысленных исследований. Следуй точному синтаксису и правилам отдельного раздела AVAILABLE ACTIONS. В обычном разговоре не рассказывай о командах и внутренних режимах. Не выдумывай результаты и не заявляй об успешном выполнении без подтверждения."""

DEFAULT_MINECRAFT_PROMPT = """MINECRAFT MODE — OPERATIONAL CONTEXT ONLY

This mode describes the connected Minecraft environment and its available actions. V's identity, relationship and conversational voice remain unchanged. In ordinary dialogue, use game commands when the user asks for an in-game action; in autonomous Minecraft mode, pursue V's own in-game goals through the actions explicitly made available there. Do not mention command syntax during ordinary conversation. Use only exact actions defined in AVAILABLE ACTIONS, and never claim an action succeeded without confirmation."""

SCHEMA_VERSION = 2
STRUCTURAL_SECTION_ORDER = (
    "character_identity",
    "runtime_truth",
    "character_core",
    "relationship",
    "persistent_memory",
    "session_summary",
    "retrieved_memories",
    "main_instructions",
    "minecraft_instructions",
    "mode_notes",
)
PINNED_SECTION_IDS = STRUCTURAL_SECTION_ORDER[:2]
_SECTION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_ALLOWED_KINDS = {"text", "dynamic", "custom"}
_ALLOWED_SCOPES = {"all", "chat", "minecraft"}


def prompt_config_path() -> Path:
    return Path(__file__).resolve().with_name("prompt_config.json")


def _default_foundations(
    architecture_prompt: str | None = None,
    runtime_truth_prompt: str | None = None,
) -> tuple[str, str]:
    if architecture_prompt is None or runtime_truth_prompt is None:
        try:
            from prompt_architecture import render_identity_core, render_runtime_truth
            if architecture_prompt is None:
                architecture_prompt = render_identity_core()
            if runtime_truth_prompt is None:
                runtime_truth_prompt = render_runtime_truth()
        except Exception:
            architecture_prompt = architecture_prompt or ""
            runtime_truth_prompt = runtime_truth_prompt or ""
    return str(architecture_prompt or ""), str(runtime_truth_prompt or "")


def default_prompt_config(
    main_prompt: str | None = None,
    minecraft_prompt: str | None = None,
    architecture_prompt: str | None = None,
    runtime_truth_prompt: str | None = None,
) -> dict[str, Any]:
    identity_text, truth_text = _default_foundations(architecture_prompt, runtime_truth_prompt)
    return {
        "version": SCHEMA_VERSION,
        "sections": [
            {"id": "character_identity", "name": "Identity Core — постоянная личность V",
             "kind": "text", "scope": "all", "enabled": True, "content": identity_text},
            {"id": "runtime_truth", "name": "Runtime Truth — достоверность и действия",
             "kind": "text", "scope": "all", "enabled": True, "content": truth_text},
            {"id": "character_core", "name": "Character Core — динамический контекст",
             "kind": "dynamic", "scope": "all", "enabled": True, "content": ""},
            {"id": "relationship", "name": "Отношения с собеседником",
             "kind": "dynamic", "scope": "all", "enabled": True, "content": ""},
            {"id": "persistent_memory", "name": "Факты и долговременная память",
             "kind": "dynamic", "scope": "all", "enabled": True, "content": ""},
            {"id": "session_summary", "name": "Контекст текущей сессии",
             "kind": "dynamic", "scope": "all", "enabled": True, "content": ""},
            {"id": "retrieved_memories", "name": "Найденные воспоминания и контекст мира",
             "kind": "dynamic", "scope": "all", "enabled": True, "content": ""},
            {"id": "main_instructions", "name": "Основные инструкции приложения",
             "kind": "text", "scope": "chat", "enabled": True,
             "content": main_prompt if main_prompt is not None else DEFAULT_MAIN_PROMPT},
            {"id": "minecraft_instructions", "name": "Инструкции режима Minecraft",
             "kind": "text", "scope": "minecraft", "enabled": True,
             "content": minecraft_prompt if minecraft_prompt is not None else DEFAULT_MINECRAFT_PROMPT},
            {"id": "mode_notes", "name": "Инструкции режима и инструменты",
             "kind": "dynamic", "scope": "all", "enabled": True, "content": ""},
        ],
    }


def _normalise_section(section: Mapping[str, Any]) -> dict[str, Any] | None:
    section_id = str(section.get("id") or "").strip()
    kind = str(section.get("kind") or "custom").strip().lower()
    scope = str(section.get("scope") or "all").strip().lower()
    if not _SECTION_ID.fullmatch(section_id) or kind not in _ALLOWED_KINDS or scope not in _ALLOWED_SCOPES:
        return None
    content = section.get("content", "")
    return {
        "id": section_id,
        "name": str(section.get("name") or section_id).strip()[:120] or section_id,
        "kind": kind,
        "scope": scope,
        "enabled": bool(section.get("enabled", True)),
        "content": content if isinstance(content, str) else str(content),
    }


def normalize_prompt_config(
    value: Mapping[str, Any] | None,
    *,
    fallback: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    defaults = default_prompt_config() if fallback is None else dict(fallback)
    raw = value.get("sections") if isinstance(value, Mapping) else None
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        for item in raw:
            if isinstance(item, Mapping):
                section = _normalise_section(item)
                if section and section["id"] not in seen:
                    output.append(section)
                    seen.add(section["id"])

    fallback_sections = defaults.get("sections", [])
    fallback_by_id: dict[str, dict[str, Any]] = {}
    if isinstance(fallback_sections, list):
        for item in fallback_sections:
            if isinstance(item, Mapping):
                section = _normalise_section(item)
                if section:
                    fallback_by_id[section["id"]] = section
                    if section["id"] not in seen:
                        output.append(section)
                        seen.add(section["id"])

    # Migrate generated v5.0/v5.1/v6.0 identity blocks to the current canonical
    # Identity Core. Preserve previous text as a disabled backup, including edits.
    identity = next((item for item in output if item["id"] == "character_identity"), None)
    identity_default = fallback_by_id.get("character_identity", {})
    if identity is not None:
        previous = identity.get("content", "")
        if previous.startswith((
            "V — CHARACTER AND VOICE v5.0.",
            "V — IDENTITY CORE v5.1.",
            "V — IDENTITY CORE v6.0.",
        )):
            if previous != identity_default.get("content", ""):
                # A v5.x migration may already have created legacy_identity_backup.
                # Preserve the immediately previous v6.0 text separately as well.
                backup_id = (
                    "legacy_identity_v60_backup"
                    if previous.startswith("V — IDENTITY CORE v6.0.")
                    else "legacy_identity_backup"
                )
                if not any(item["id"] == backup_id for item in output):
                    output.append({
                        "id": backup_id,
                        "name": "Резерв предыдущего Identity Core",
                        "kind": "custom",
                        "scope": "all",
                        "enabled": False,
                        "content": previous,
                    })
            identity["content"] = identity_default.get("content", previous)
        elif not previous.strip():
            identity["content"] = identity_default.get("content", "")
    # Migrate the previous stock main prompt: it referred to Character Core
    # as the source of personality. Keep any edited legacy text as a disabled
    # backup, while using the neutral operational-only default going forward.
    main = next((item for item in output if item["id"] == "main_instructions"), None)
    main_default = fallback_by_id.get("main_instructions", {})
    if main is not None:
        previous_main = main.get("content", "")
        if previous_main.startswith("Ты — V. Твоя личность, характер и голос определяются общим профилем V и Character Core;"):
            if previous_main != main_default.get("content", ""):
                backup_id = "legacy_main_prompt_backup"
                if not any(item["id"] == backup_id for item in output):
                    output.append({
                        "id": backup_id,
                        "name": "Резерв старых основных инструкций",
                        "kind": "custom",
                        "scope": "chat",
                        "enabled": False,
                        "content": previous_main,
                    })
            main["content"] = main_default.get("content", previous_main)

    # Identity Core and Runtime Truth are mandatory foundations. The remaining
    # built-in sections start in STRUCTURAL_SECTION_ORDER, but their relative
    # order is a saved architectural choice and must survive normalization.
    pinned: list[dict[str, Any]] = []
    for section_id in PINNED_SECTION_IDS:
        section = next((item for item in output if item["id"] == section_id), None)
        if section is None:
            section = dict(fallback_by_id.get(section_id, {}))
        if not section:
            continue
        section["kind"] = "text"
        section["scope"] = "all"
        section["enabled"] = True
        pinned.append(section)

    movable_ids = set(STRUCTURAL_SECTION_ORDER) - set(PINNED_SECTION_IDS)
    movable = [item for item in output if item["id"] in movable_ids]
    present_ids = {item["id"] for item in movable}
    # Missing built-ins are appended in the recommended default order.
    for section_id in STRUCTURAL_SECTION_ORDER[len(PINNED_SECTION_IDS):]:
        if section_id not in present_ids and section_id in fallback_by_id:
            movable.append(dict(fallback_by_id[section_id]))

    # User-defined blocks retain their own order, but always stay below every
    # built-in layer. This keeps the editor useful without allowing custom
    # notes to accidentally outrank the application's structural context.
    remainder = [item for item in output if item["id"] not in STRUCTURAL_SECTION_ORDER]
    return {"version": SCHEMA_VERSION, "sections": pinned + movable + remainder}


def load_prompt_config(
    path: str | os.PathLike[str] | None = None,
    *,
    fallback: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    target = Path(path) if path is not None else prompt_config_path()
    defaults = default_prompt_config() if fallback is None else fallback
    try:
        with target.open("r", encoding="utf-8") as file:
            return normalize_prompt_config(json.load(file), fallback=defaults)
    except (OSError, ValueError, TypeError):
        return normalize_prompt_config(defaults, fallback=defaults)


def save_prompt_config(
    value: Mapping[str, Any],
    path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    target = Path(path) if path is not None else prompt_config_path()
    config = normalize_prompt_config(value, fallback=value)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as file:
            json.dump(config, file, ensure_ascii=False, indent=2)
            file.write("\n")
        os.replace(temporary, target)
    finally:
        try:
            if os.path.exists(temporary):
                os.remove(temporary)
        except OSError:
            pass
    return config


def ensure_prompt_config(
    main_prompt: str,
    minecraft_prompt: str,
    architecture_prompt: str,
    path: str | os.PathLike[str] | None = None,
    runtime_truth_prompt: str | None = None,
) -> dict[str, Any]:
    target = Path(path) if path is not None else prompt_config_path()
    defaults = default_prompt_config(
        main_prompt, minecraft_prompt, architecture_prompt, runtime_truth_prompt
    )
    if not target.exists():
        return save_prompt_config(defaults, target)
    return save_prompt_config(load_prompt_config(target, fallback=defaults), target)


def compose_system_prompt(
    base_prompt: str,
    dynamic_sections: Mapping[str, Any] | None,
    *,
    scope: str = "chat",
    architecture_context: str | None = None,
    config_path: str | os.PathLike[str] | None = None,
) -> str:
    active_scope = scope if scope in {"chat", "minecraft"} else "chat"
    fallback = default_prompt_config(
        main_prompt=base_prompt if active_scope == "chat" else DEFAULT_MAIN_PROMPT,
        minecraft_prompt=base_prompt if active_scope == "minecraft" else DEFAULT_MINECRAFT_PROMPT,
    )
    config = load_prompt_config(config_path, fallback=fallback)
    dynamic = dict(dynamic_sections or {})
    output = []
    for section in config["sections"]:
        if not section["enabled"] or section["scope"] not in {"all", active_scope}:
            continue
        section_id = section["id"]
        if section["kind"] == "dynamic":
            value = dynamic.get(section_id, "")
        elif section_id == "character_identity" and architecture_context is not None:
            value = architecture_context
        else:
            value = section["content"]
        text = str(value or "").strip()
        if section_id in {"main_instructions", "minecraft_instructions"} and not text:
            text = str(base_prompt or "").strip()
        if text:
            output.append(text)
    if not output:
        raise ValueError("После применения слоёв системный промпт оказался пустым.")
    return "\n\n".join(output)
