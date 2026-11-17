from __future__ import annotations

import pytest

from aircam import keymap


def test_letters_and_digits() -> None:
    assert keymap.key_code("a") == 30
    assert keymap.key_code("0") == 11
    assert keymap.key_code("1") == 2


def test_aliases_and_symbols() -> None:
    assert keymap.key_code("esc") == keymap.key_code("escape") == 1
    assert keymap.key_code(".") == keymap.key_code("dot") == 52
    assert keymap.key_code(",") == 51
    assert keymap.key_code(" ") == keymap.key_code("space") == 57


def test_case_and_whitespace_are_ignored() -> None:
    assert keymap.key_code("  Space ") == 57
    assert keymap.key_code("LEFTCTRL") == 29


def test_unknown_key_raises() -> None:
    with pytest.raises(KeyError):
        keymap.key_code("definitely-not-a-key")


def test_resolve_all_reports_every_bad_name() -> None:
    with pytest.raises(KeyError) as excinfo:
        keymap.resolve_all(["a", "nope", "also-nope"])
    message = str(excinfo.value)
    assert "nope" in message and "also-nope" in message


def test_round_trip_name() -> None:
    assert keymap.key_name(keymap.key_code("space")) == "space"


def test_search() -> None:
    names = keymap.search("shift")
    assert "leftshift" in names and "rightshift" in names
