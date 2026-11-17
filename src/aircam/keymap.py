"""Linux key names to evdev key codes.

The authoritative list lives in ``/usr/include/linux/input-event-codes.h``.
We parse it when it is available and fall back to a small built-in table so the
tool still starts on systems without kernel headers installed.
"""

from __future__ import annotations

import re
from pathlib import Path

HEADER = Path("/usr/include/linux/input-event-codes.h")

# Fallback for the keys aircam ships with plus the usual modifiers. Values are
# the stable Linux input event codes.
_FALLBACK: dict[str, int] = {
    "esc": 1,
    "1": 2,
    "2": 3,
    "3": 4,
    "4": 5,
    "5": 6,
    "6": 7,
    "7": 8,
    "8": 9,
    "9": 10,
    "0": 11,
    "minus": 12,
    "equal": 13,
    "backspace": 14,
    "tab": 15,
    "q": 16,
    "w": 17,
    "e": 18,
    "r": 19,
    "t": 20,
    "y": 21,
    "u": 22,
    "i": 23,
    "o": 24,
    "p": 25,
    "leftbrace": 26,
    "rightbrace": 27,
    "enter": 28,
    "leftctrl": 29,
    "a": 30,
    "s": 31,
    "d": 32,
    "f": 33,
    "g": 34,
    "h": 35,
    "j": 36,
    "k": 37,
    "l": 38,
    "semicolon": 39,
    "apostrophe": 40,
    "grave": 41,
    "leftshift": 42,
    "backslash": 43,
    "z": 44,
    "x": 45,
    "c": 46,
    "v": 47,
    "b": 48,
    "n": 49,
    "m": 50,
    "comma": 51,
    "dot": 52,
    "slash": 53,
    "rightshift": 54,
    "leftalt": 56,
    "space": 57,
    "capslock": 58,
    "f1": 59,
    "f2": 60,
    "f3": 61,
    "f4": 62,
    "f5": 63,
    "f6": 64,
    "f7": 65,
    "f8": 66,
    "f9": 67,
    "f10": 68,
    "numlock": 69,
    "scrolllock": 70,
    "f11": 87,
    "f12": 88,
    "rightctrl": 97,
    "rightalt": 100,
    "home": 102,
    "up": 103,
    "pageup": 104,
    "left": 105,
    "right": 106,
    "end": 107,
    "down": 108,
    "pagedown": 109,
    "insert": 110,
    "delete": 111,
    "leftmeta": 125,
    "rightmeta": 126,
    "playpause": 164,
    "stop": 166,
    "nextsong": 163,
    "previoussong": 165,
}

# Names people actually type, mapped onto the kernel spelling.
_ALIASES: dict[str, str] = {
    "escape": "esc",
    "return": "enter",
    "ctrl": "leftctrl",
    "control": "leftctrl",
    "shift": "leftshift",
    "alt": "leftalt",
    "meta": "leftmeta",
    "super": "leftmeta",
    "win": "leftmeta",
    "cmd": "leftmeta",
    "del": "delete",
    "ins": "insert",
    "pgup": "pageup",
    "pgdn": "pagedown",
    "period": "dot",
    ".": "dot",
    ",": "comma",
    ";": "semicolon",
    "'": "apostrophe",
    "/": "slash",
    "\\": "backslash",
    "-": "minus",
    "=": "equal",
    "[": "leftbrace",
    "]": "rightbrace",
    "`": "grave",
    " ": "space",
    "{": "leftbrace",
    "}": "rightbrace",
}

_CACHE: dict[str, int] | None = None


def _load_header() -> dict[str, int]:
    table: dict[str, int] = {}
    try:
        text = HEADER.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return table
    for line in text.splitlines():
        m = re.match(r"#define\s+KEY_([A-Z0-9_]+)\s+(0x[0-9a-fA-F]+|\d+)", line)
        if not m:
            continue
        name, value = m.group(1), m.group(2)
        if name in {"MAX", "CNT", "MIN_INTERESTING"}:
            continue
        try:
            table[name.lower()] = int(value, 0)
        except ValueError:
            continue
    return table


def key_table() -> dict[str, int]:
    """All known key names (kernel spellings) mapped to evdev codes."""

    global _CACHE
    if _CACHE is None:
        table = dict(_FALLBACK)
        table.update(_load_header())
        _CACHE = table
    return _CACHE


def normalize(name: str) -> str:
    lowered = name.lower()
    if lowered in _ALIASES:
        return _ALIASES[lowered]
    key = name.strip().lower()
    return _ALIASES.get(key, key)


def key_code(name: str) -> int:
    """Resolve a key name to an evdev code.

    Raises:
        KeyError: if the name is unknown.
    """

    key = normalize(name)
    table = key_table()
    if key in table:
        return table[key]
    compact = key.replace("_", "").replace("-", "")
    if compact in table:
        return table[compact]
    raise KeyError(f"unknown key name: {name!r}")


def key_name(code: int) -> str:
    for name, value in key_table().items():
        if value == code:
            return name
    return f"code{code}"


def resolve_all(names: list[str] | tuple[str, ...]) -> dict[str, int]:
    """Resolve many names at once, reporting every bad name in one error."""

    resolved: dict[str, int] = {}
    bad: list[str] = []
    for name in names:
        try:
            resolved[name] = key_code(name)
        except KeyError:
            bad.append(name)
    if bad:
        raise KeyError("unknown key names: " + ", ".join(repr(b) for b in bad))
    return resolved


def search(pattern: str) -> list[str]:
    needle = pattern.strip().lower()
    return sorted(name for name in key_table() if needle in name)
