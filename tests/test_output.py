from __future__ import annotations

from aircam import keymap
from aircam.output import DryRunKeyboard, KeyState


def codes(*names: str) -> list[int]:
    return [keymap.key_code(n) for n in names]


def test_press_and_release_only_on_change() -> None:
    kb = DryRunKeyboard()
    state = KeyState(kb, codes("a", "s", "d"))

    state.apply({1})
    assert kb.held == {keymap.key_code("s")}
    state.apply({1})
    assert [entry[0] for entry in kb.log] == ["press"]

    state.apply({2})
    assert kb.held == {keymap.key_code("d")}
    assert [entry[0] for entry in kb.log] == ["press", "release", "press"]


def test_unknown_zone_is_ignored() -> None:
    kb = DryRunKeyboard()
    state = KeyState(kb, codes("a"))
    state.apply({5})
    assert kb.held == set()


def test_release_all() -> None:
    kb = DryRunKeyboard()
    state = KeyState(kb, codes("a", "b"))
    state.apply({0, 1})
    state.release_all()
    assert kb.held == set()
    assert state.held == set()


def test_simple_mode_uses_one_key() -> None:
    kb = DryRunKeyboard()
    state = KeyState(kb, codes("a", "b"), simple_code=keymap.key_code("space"))
    state.apply({0})
    assert kb.held == {keymap.key_code("space")}
    state.apply({1})
    assert [entry[0] for entry in kb.log] == ["press"]


def test_close_releases_held_keys() -> None:
    kb = DryRunKeyboard()
    kb.press(keymap.key_code("a"))
    kb.close()
    assert kb.held == set()


class RecordingBackend(DryRunKeyboard):
    """Records batched transitions so the KeyState contract is visible."""

    name = "recording"

    def __init__(self) -> None:
        super().__init__()
        self.transitions: list[tuple[set[int], set[int]]] = []

    def set_state(self, held: set[int], wanted: set[int]) -> None:
        self.transitions.append((set(held), set(wanted)))
        super().set_state(held, wanted)


def test_key_state_batches_a_zone_change() -> None:
    kb = RecordingBackend()
    state = KeyState(kb, codes("a", "s", "d"))
    state.apply({1})
    state.apply({2})
    assert kb.transitions == [
        (set(), {keymap.key_code("s")}),
        ({keymap.key_code("s")}, {keymap.key_code("d")}),
    ]
    assert kb.held == {keymap.key_code("d")}


def test_key_state_skips_unchanged_zones() -> None:
    kb = RecordingBackend()
    state = KeyState(kb, codes("a", "s"))
    state.apply({1})
    state.apply({1})
    assert len(kb.transitions) == 1


def test_release_all_is_one_transition() -> None:
    kb = RecordingBackend()
    state = KeyState(kb, codes("a", "b"))
    state.apply({0, 1})
    state.release_all()
    assert kb.transitions[-1] == ({keymap.key_code("a"), keymap.key_code("b")}, set())
    assert kb.held == set()


def test_uinput_writes_one_report_per_transition(monkeypatch) -> None:
    from aircam import output as output_mod

    written: list[bytes] = []
    monkeypatch.setattr(output_mod.os, "write", lambda fd, data: written.append(data) or len(data))

    kb = output_mod.UinputKeyboard.__new__(output_mod.UinputKeyboard)
    kb._fd = 1
    kb._held = set()
    a, b = keymap.key_code("a"), keymap.key_code("b")

    kb.set_state(set(), {a})
    kb.set_state({a}, {b})
    kb.set_state({b}, set())

    assert len(written) == 3
    # Every payload ends with exactly one SYN_REPORT.
    events = [
        output_mod.EVENT.unpack_from(payload, offset)
        for payload in written
        for offset in range(0, len(payload), output_mod.EVENT.size)
    ]
    codes = [(type_, code, value) for _, _, type_, code, value in events]
    assert codes == [
        (output_mod.EV_KEY, a, 1), (output_mod.EV_SYN, 0, 0),
        (output_mod.EV_KEY, a, 0), (output_mod.EV_KEY, b, 1),
        (output_mod.EV_SYN, 0, 0),
        (output_mod.EV_KEY, b, 0), (output_mod.EV_SYN, 0, 0),
    ]
    for payload in written:
        assert len(payload) % output_mod.EVENT.size == 0
        last = output_mod.EVENT.unpack_from(payload, len(payload) - output_mod.EVENT.size)
        assert last[2:] == (output_mod.EV_SYN, 0, 0)


def test_uinput_skips_a_noop_transition(monkeypatch) -> None:
    from aircam import output as output_mod

    written: list[bytes] = []
    monkeypatch.setattr(output_mod.os, "write", lambda fd, data: written.append(data) or len(data))

    kb = output_mod.UinputKeyboard.__new__(output_mod.UinputKeyboard)
    kb._fd = 1
    kb._held = set()
    kb.set_state(set(), set())
    assert written == []


def test_uinput_advertises_the_full_keyboard_block() -> None:
    """udev only tags ``ID_INPUT_KEYBOARD`` for a full ``KEY_ESC..KEY_D`` block.

    Without that tag libinput ignores the device and Wine's winebus falls back
    to a HID keypad, so the game's ``GetAsyncKeyState`` polling never sees us.
    """

    from aircam import output as output_mod

    keys = output_mod.advertised_keys(codes("b", "n", "c", "v", "z", "x"))

    assert set(range(1, 32)) <= set(keys)
    # Word 0 of the key bitmap must satisfy udev's 0xFFFFFFFE mask.
    word0 = 0
    for code in keys:
        if code < 64:
            word0 |= 1 << code
    assert word0 & 0xFFFFFFFE == 0xFFFFFFFE
    assert keys == sorted(set(keys))
    for name in ("b", "n", "c", "v", "z", "x", "space"):
        assert keymap.key_code(name) in keys
