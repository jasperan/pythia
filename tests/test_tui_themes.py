"""Tests for TUI theme cycling."""

from pythia.tui.app import PythiaApp, AVAILABLE_THEMES
from pythia.config import PythiaConfig


def test_available_themes_list():
    assert "dark" in AVAILABLE_THEMES
    assert "light" in AVAILABLE_THEMES
    assert AVAILABLE_THEMES == ["dark", "light"]


def test_theme_cycle_wraps():
    config = PythiaConfig()
    app = PythiaApp(config, auto_start=False)
    assert app._current_theme == "dark"
    app._cycle_theme()
    assert app._current_theme == "light"
    app._cycle_theme()
    assert app._current_theme == "dark"
