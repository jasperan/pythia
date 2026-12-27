"""Slugs and the research log."""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime, UTC
from pathlib import Path

# Filler words dropped when building slugs. Includes question words so slugs
# stay focused on the topic ("what-are-X" -> "x"). Built once at import time.
_SLUG_FILLERS = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "of",
        "for",
        "to",
        "in",
        "on",
        "at",
        "and",
        "or",
        "but",
        "with",
        "between",
        "what",
        "are",
        "how",
        "why",
        "do",
        "does",
        "did",
        "can",
        "could",
        "would",
        "should",
        "will",
        "shall",
        "from",
        "by",
        "about",
        "into",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "up",
        "down",
        "out",
        "off",
        "over",
        "under",
        "again",
        "further",
        "then",
        "once",
        "here",
        "there",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "this",
        "that",
        "these",
        "those",
        "its",
        "it",
    }
)


def generate_slug(text: str, max_words: int = 5) -> str:
    """Generate a URL-safe slug from arbitrary text.

    Rules (matching Feynman conventions):
    - Lowercase, hyphens as separators
    - No filler words
    - Max `max_words` words
    - Only alphanumeric and hyphens
    - Max 60 characters total

    Examples:
        >>> generate_slug("What are the tradeoffs between RISC-V and ARM for edge AI?")
        'tradeoffs-risc-v-arm-edge'
        >>> generate_slug("Cloud sandbox pricing comparison 2024")
        'cloud-sandbox-pricing-comparison-2024'
    """
    text = unicodedata.normalize("NFKD", text).lower()

    words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text)
    meaningful = [w for w in words if w not in _SLUG_FILLERS and len(w) > 1]

    slug_words = meaningful[:max_words]

    slug = "-".join(slug_words)

    if len(slug) > 60:
        slug = slug[:60].rsplit("-", 1)[0]

    return slug or "research"


class ResearchLog:
    """An append-only lab notebook for research sessions, kept in ``.pythia/research/LOG.md``."""

    def __init__(self, workspace_dir: Path | str | None = None):
        root = Path(workspace_dir) if workspace_dir else Path.cwd()
        self.directory = root / ".pythia" / "research"
        self.path = self.directory / "LOG.md"

    def append(self, slug: str, action: str, details: str = "") -> None:
        """Add one entry: which session, what happened, and any detail worth keeping."""
        self.directory.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
        with self.path.open("a") as log:
            log.write(f"## [{timestamp}] `{slug}` — {action}\n\n{details}\n\n")
