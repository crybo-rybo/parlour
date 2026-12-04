"""Terminal safety and path validation utilities."""

from __future__ import annotations

import re
from pathlib import Path

# Matches ANSI CSI, OSC, and other 2-byte ESC sequences.
_ANSI_RE = re.compile(
    r"\x1b(?:"
    r"\[[0-?]*[ -/]*[@-~]"  # CSI
    r"|\][^\x07\x1b]*(?:\x07|\x1b\\)"  # OSC
    r"|[@-Z\\-_]"  # Fe/Fp
    r")"
)
_CTRL_KEEP_NEWLINE_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_CTRL_SINGLE_LINE_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_SAFE_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def sanitize_text(text: str, *, allow_newlines: bool = True) -> str:
    """Strip ANSI escape sequences and unsafe terminal control characters."""
    cleaned = _ANSI_RE.sub("", text)
    if allow_newlines:
        cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
        return _CTRL_KEEP_NEWLINE_RE.sub("", cleaned)
    return _CTRL_SINGLE_LINE_RE.sub(" ", cleaned).strip()


def validate_safe_slug(value: str, label: str = "identifier") -> str:
    """Ensure an identifier/slot name is path-safe and contains no traversal."""
    if not _SAFE_SLUG_RE.match(value):
        raise ValueError(
            f"Invalid {label} {value!r}: must match ^[a-z0-9][a-z0-9_-]{{0,63}}$"
        )
    return value


def resolve_safe_child(base_dir: Path, filename: str) -> Path:
    """Resolve a child path inside base_dir, rejecting path traversal."""
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / filename).resolve()
    try:
        candidate.relative_to(base_resolved)
    except ValueError as exc:
        raise ValueError(f"Path traversal rejected: {filename!r}") from exc
    return candidate
