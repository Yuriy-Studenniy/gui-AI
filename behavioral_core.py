"""Compatibility surface for V behavior and autonomous initiative parsing.

The single source of personality instructions is prompt_architecture.py.
"""
import re

from prompt_architecture import PROMPT_ARCHITECTURE_VERSION, render_prompt_architecture

BEHAVIORAL_CORE_VERSION = PROMPT_ARCHITECTURE_VERSION
BEHAVIORAL_CORE_PROMPT = render_prompt_architecture()

INITIATIVE_QUIET_MARKER = "[V:QUIET]"
INITIATIVE_OBSERVE_SCREEN_MARKER = "[V:OBSERVE_SCREEN]"


def parse_initiative_output(output: str) -> tuple[str, str]:
    """Parse the autonomous control protocol: quiet, observe_screen, or speak."""
    text = str(output or '').strip()
    if not text:
        return "quiet", ""
    normalized = text.upper()
    if INITIATIVE_QUIET_MARKER in normalized:
        return "quiet", ""
    if INITIATIVE_OBSERVE_SCREEN_MARKER in normalized:
        return "observe_screen", ""
    if text.casefold() in {'...', 'молчу', 'тишина', 'нечего сказать', 'ничего'}:
        return "quiet", ""
    return "speak", text


def parse_autonomous_output(output: str) -> tuple[str, str]:
    """Parse V's autonomous choice or one allow-listed read-only tool request.

    Returns (kind, value), where kind is empty, quiet, observe_screen, search,
    read, diary_read, list_windows, unsupported, or speak.
    """
    text = str(output or "").strip()
    if not text:
        return "empty", ""

    normalized = text.casefold()
    if INITIATIVE_QUIET_MARKER.casefold() in normalized or normalized in {
        "...", "молчу", "тишина", "нечего сказать", "ничего"
    }:
        return "quiet", ""
    if INITIATIVE_OBSERVE_SCREEN_MARKER.casefold() in normalized:
        return "observe_screen", ""

    patterns = (
        ("search", r"\[SEARCH:([^\]\r\n]{1,400})\]"),
        ("read", r"\[READ:([^\]\r\n]{1,1000})\]"),
    )
    for kind, pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return kind, match.group(1).strip()

    if re.search(r"\[FILE:read\]", text, re.IGNORECASE):
        return "diary_read", ""
    if re.search(r"\[COMPUTER:list_windows\]", text, re.IGNORECASE):
        return "list_windows", ""

    unsupported = re.search(
        r"\[(?:FILE|COMPUTER|MC):[^\]]+\]", text, re.IGNORECASE
    )
    if unsupported:
        return "unsupported", unsupported.group(0)

    if normalized in {"", "...", "—", "ничего"}:
        return "quiet", ""
    return "speak", text


def render_behavioral_prompt() -> str:
    """Backward-compatible alias for the single layered prompt architecture."""
    return render_prompt_architecture()
