"""ASCII logo banner — Pythia, Pi/agent-harness style."""

from rich.text import Text
from textual.widgets import Static
from pythia.tui import colors

_SUBTITLE = "Search. Connect. Understand."
_NAV = "search \u00b7 research \u00b7 history \u00b7 system"


def build_logo_text() -> Text:
    logo = Text()
    logo.append("◈ Pythia\n", style=colors.PRIMARY)
    logo.append(f"{_SUBTITLE}\n", style=colors.MUTED)
    logo.append(f"\n{_NAV}", style=colors.SUBTEXT)
    logo.append("\nType a question below · /help for commands", style=colors.MUTED)
    return logo


class LogoBanner(Static):
    DEFAULT_CSS = """
    LogoBanner {
        padding: 1 0;
        margin: 0 0 1 0;
        content-align: left middle;
    }
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(build_logo_text(), **kwargs)
