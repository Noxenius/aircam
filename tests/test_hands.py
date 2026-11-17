from __future__ import annotations

from aircam.hands import HandGate, HandGates, split_hands
from aircam.tracker import Hand


def gate(**kwargs) -> HandGate:
    base = dict(threshold=0.5, hysteresis=0.0, release_delay=0.0, min_dwell=0.0)
    base.update(kwargs)
    return HandGate(**base)


def hand(x: float, y: float, label: str = "any") -> Hand:
    return Hand(palm_x=x, palm_y=y, scale=0.2, landmarks=[(x, y)] * 21,
                label=label, score=0.9)


def test_above_the_line_presses() -> None:
    g = gate()
    assert g.update(0.2, 0.0) is True
    assert g.state == "pressed"
    assert g.update(0.2, 0.1) is True


def test_below_the_line_releases_after_the_delay() -> None:
    g = gate(release_delay=0.1)
    assert g.update(0.2, 0.0) is True
    assert g.update(0.9, 0.05) is True
    assert g.state == "releasing"
    assert g.update(0.9, 0.2) is False
    assert g.state == "idle"


def test_coming_back_up_cancels_the_release() -> None:
    g = gate(release_delay=0.1)
    g.update(0.2, 0.0)
    assert g.update(0.9, 0.05) is True
    assert g.update(0.2, 0.08) is True
    assert g.state == "pressed"
    assert g.update(0.9, 0.2) is True


def test_missing_hand_counts_as_below() -> None:
    g = gate(release_delay=0.0)
    g.update(0.2, 0.0)
    assert g.update(None, 0.1) is False


def test_hysteresis_holds_a_hand_on_the_line() -> None:
    g = gate(hysteresis=0.05, release_delay=0.1)
    assert g.update(0.4, 0.0) is True
    # 1% below the threshold but inside the band: still pressed.
    assert g.update(0.51, 0.1) is True
    # Clearly below the release line: releasing.
    assert g.update(0.6, 0.2) is True
    assert g.state == "releasing"


def test_min_dwell_filters_a_short_excursion() -> None:
    g = gate(min_dwell=0.05)
    assert g.update(0.2, 0.0) is False
    assert g.update(0.9, 0.02) is False
    assert g.update(0.2, 0.04) is False
    assert g.update(0.2, 0.1) is True


def test_gates_map_left_and_right_to_zones() -> None:
    gates = HandGates(gate(), gate())
    assert gates.update(0.2, None, 0.0) == {0}
    assert gates.update(0.2, 0.3, 0.1) == {0, 1}
    assert gates.update(None, None, 0.2) == set()


def test_split_hands_uses_the_labels() -> None:
    left = hand(0.8, 0.4, "left")
    right = hand(0.2, 0.4, "right")
    got_left, got_right = split_hands([right, left])
    assert got_left is left and got_right is right


def test_split_hands_falls_back_to_image_order() -> None:
    first = hand(0.2, 0.4)
    second = hand(0.8, 0.4)
    got_left, got_right = split_hands([second, first])
    assert got_left is first and got_right is second


def test_split_hands_with_one_hand() -> None:
    only = hand(0.5, 0.4)
    assert split_hands([only]) == (only, None)
    assert split_hands([]) == (None, None)
