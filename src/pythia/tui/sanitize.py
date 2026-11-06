"""Neutralise terminal control characters in text that came from the network.

Search titles, snippets and LLM output are attacker-influenced. Rich keeps ESC (0x1b) and Textual
writes it to the terminal, so an untrusted string could set the window title (OSC 0), write the
clipboard (OSC 52) or rewrite the screen. Everything the TUI receives from the API passes through
:func:`sanitize_payload` before it reaches a widget.
"""

from __future__ import annotations

import re
from typing import Any

# C0 controls except tab (0x09) and newline (0x0a), DEL, and the C1 range (0x80-0x9f).
_CONTROL_CHARS = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def strip_control(value: str) -> str:
    """Remove C0 (except tab/newline), DEL and C1 control characters from ``value``."""
    return _CONTROL_CHARS.sub("", value)


def sanitize_payload(value: Any) -> Any:
    """Recursively apply :func:`strip_control` to every string in decoded JSON."""
    if isinstance(value, str):
        return strip_control(value)
    if isinstance(value, list):
        return [sanitize_payload(item) for item in value]
    if isinstance(value, dict):
        return {key: sanitize_payload(item) for key, item in value.items()}
    return value
