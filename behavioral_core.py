"""Compatibility surface for V behavior and autonomous initiative parsing.

The single source of personality instructions is prompt_architecture.py.
"""
from prompt_architecture import PROMPT_ARCHITECTURE_VERSION, render_prompt_architecture

BEHAVIORAL_CORE_VERSION = PROMPT_ARCHITECTURE_VERSION
BEHAVIORAL_CORE_PROMPT = render_prompt_architecture()

INITIATIVE_QUIET_MARKER = "[V:QUIET]"
INITIATIVE_OBSERVE_SCREEN_MARKER = "[V:OBSERVE_SCREEN]"


def parse_initiative_output(output: str) -> tuple[str, str]:
    """Parse the autonomous control protocol: quiet, observe_screen, or speak."""
    text = str(output or '').strip()
    normalized = text.upper()
    if INITIATIVE_QUIET_MARKER in normalized:
        return "quiet", ""
    if INITIATIVE_OBSERVE_SCREEN_MARKER in normalized:
        return "observe_screen", ""
    if len(text) < 4 or text.casefold() in {'...', 'молчу', 'тишина', 'нечего сказать', 'ничего'}:
        return "quiet", ""
    return "speak", text


def render_behavioral_prompt() -> str:
    """Backward-compatible alias for the single layered prompt architecture."""
    return render_prompt_architecture()
