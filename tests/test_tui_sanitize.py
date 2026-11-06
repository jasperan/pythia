"""Regression tests: terminal control sequences from the network must not reach widgets."""

from pythia.tui.sanitize import sanitize_payload, strip_control

EVIL = "hello\x1b]0;PWNED\x1b\\\x1b]52;c;ZHVtbXk=\x07\x9bworld"


def test_strip_control_removes_esc_and_c1():
    out = strip_control(EVIL)
    assert "\x1b" not in out and "\x07" not in out and "\x9b" not in out
    assert out.startswith("hello") and out.endswith("world")


def test_strip_control_keeps_newline_and_tab():
    assert strip_control("a\tb\nc") == "a\tb\nc"


def test_sanitize_payload_is_recursive():
    data = {"title": EVIL, "n": 3, "items": [{"url": EVIL}, EVIL]}
    out = sanitize_payload(data)
    assert out["n"] == 3
    assert "\x1b" not in out["title"] and "\x1b" not in out["items"][0]["url"]
    assert "\x1b" not in out["items"][1]
