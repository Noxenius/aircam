from __future__ import annotations

import pytest

from aircam.mapper import ZoneMapper, diff_keys


def mapper(**kwargs) -> ZoneMapper:
    base = dict(count=6, top=0.0, bottom=1.0, dead_zone=0.0, hysteresis=0.0,
                release_delay=0.0, min_dwell=0.0, hold=0.0)
    base.update(kwargs)
    return ZoneMapper(**base)


def test_raw_zone_splits_the_band_evenly() -> None:
    m = mapper()
    assert m.raw_zone(0.0) == 0
    assert m.raw_zone(0.16) == 0
    assert m.raw_zone(0.17) == 1
    assert m.raw_zone(0.5) == 3
    assert m.raw_zone(1.0) == 5


def test_above_the_band_clamps_to_the_first_row() -> None:
    m = mapper(top=0.2, bottom=0.8)
    assert m.raw_zone(0.1) == 0
    assert m.raw_zone(0.5) == 3


def test_below_the_band_is_out_of_range() -> None:
    # The bottom is not clamped: past the last tile there are no tiles at all.
    m = mapper(top=0.2, bottom=0.8)
    assert m.raw_zone(0.9) is None


def test_clamping_can_be_disabled() -> None:
    m = mapper(top=0.2, bottom=0.8, clamp=False)
    assert m.raw_zone(0.1) is None
    assert m.raw_zone(0.9) is None
    assert m.raw_zone(0.5) == 3


def test_reaching_past_the_first_row_keeps_its_key() -> None:
    m = mapper(top=0.2, bottom=0.8)
    assert m.update(0.25, 0.0) == {0}
    # Above the band: the first row stays held, no gap.
    assert m.update(0.05, 0.1) == {0}
    assert m.update(0.0, 0.2) == {0}


def test_the_dead_zone_holds_nothing() -> None:
    # The strip below the last tile has no tiles, so a hand there releases
    # instead of being pinned to the nearest row.
    m = mapper(top=0.1, bottom=0.9, dead_zone=0.1)
    assert m.update(0.5, 0.0) == {3}
    assert m.update(0.85, 0.1) == set()
    assert m.update(0.89, 0.2) == set()
    # Back into the tiles: the key comes straight back.
    assert m.update(0.5, 0.3) == {3}


def test_the_dead_zone_is_not_a_tile() -> None:
    m = mapper(top=0.0, bottom=1.0, dead_zone=0.2)
    assert m.tiles_bottom == pytest.approx(0.8)
    assert m.raw_zone(0.79) == 5
    assert m.raw_zone(0.81) is None
    # The six tiles share the space above the dead zone, not the whole band.
    assert m.zone_bounds(5)[1] == pytest.approx(0.8)
    assert m.zone_bounds(0)[0] == pytest.approx(0.0)


def test_zone_bounds_are_contiguous() -> None:
    m = mapper(top=0.1, bottom=0.9)
    for index in range(5):
        assert m.zone_bounds(index)[1] == pytest.approx(m.zone_bounds(index + 1)[0])


def test_update_holds_exactly_one_zone() -> None:
    m = mapper()
    assert m.update(0.05, 0.0) == {0}
    assert m.update(0.95, 0.1) == {5}


def test_hand_loss_releases_after_the_hold() -> None:
    # With a positive hold, a hand that stops in the air keeps its key for that
    # window and only then releases.
    m = mapper(lost_grace=0.1, hold=1.5)
    assert m.update(0.5, 1.0) == {3}
    assert m.update(None, 1.05) == {3}
    assert m.update(None, 2.0) == {3}
    assert m.update(None, 2.6) == set()


def test_a_still_hand_holds_indefinitely_by_default() -> None:
    # hold == 0 means "until something moves it": a hand that stops in the air
    # keeps its key however long it rests there.
    m = mapper()
    assert m.update(0.5, 0.0) == {3}
    assert m.update(None, 30.0) == {3}
    assert m.update(None, 3600.0) == {3}


def test_a_still_hand_keeps_its_zone_until_the_hold_expires() -> None:
    m = mapper(hold=1.0)
    assert m.update(0.5, 0.0) == {3}
    # No new position for a second: still held.
    assert m.update(None, 0.9) == {3}
    assert m.update(None, 1.1) == set()


def test_release_delay_keeps_the_old_zone_held() -> None:
    m = mapper(release_delay=0.05)
    assert m.update(0.05, 0.0) == {0}
    # Moving down releases the top row and takes the bottom one: only one row is
    # ever held, and the delay cannot keep both down at once.
    assert m.update(0.95, 0.02) == {5}
    assert m.update(0.95, 0.2) == {5}


def test_only_the_highest_row_is_ever_held() -> None:
    # A release delay on a lower row must not double a note while the hand is
    # already in a higher one.
    m = mapper(release_delay=0.05)
    assert m.update(0.95, 0.0) == {5}
    assert m.update(0.05, 0.02) == {0}
    assert m.update(0.05, 0.2) == {0}


def test_min_dwell_filters_short_excursions() -> None:
    m = mapper(min_dwell=0.05)
    assert m.update(0.05, 0.0) == {0}
    # A 20 ms hop into zone 4 must not be reported.
    assert m.update(0.7, 0.01) == {0}
    assert m.update(0.05, 0.02) == {0}
    # A sustained move is accepted once the dwell elapses.
    assert m.update(0.7, 0.1) == {0}
    assert m.update(0.7, 0.2) == {4}


def test_hysteresis_keeps_a_hand_near_a_boundary() -> None:
    m = mapper(hysteresis=0.05)
    assert m.update(0.30, 0.0) == {1}
    # 0.5% past the edge: still zone 1 thanks to the sticky band.
    assert m.update(0.336, 0.1) == {1}
    # Well past the edge: zone 2.
    assert m.update(0.45, 0.2) == {2}


def test_simple_mode_uses_the_whole_band_as_one_zone() -> None:
    m = mapper(simple=True)
    assert m.update(0.02, 0.0) == {0}
    assert m.update(0.98, 0.1) == {0}


def test_reset_drops_everything() -> None:
    m = mapper()
    m.update(0.5, 0.0)
    m.reset()
    assert m.pressed == set()
    assert m.zone is None


def test_diff_keys() -> None:
    assert diff_keys({1, 2}, {2, 3}) == ({3}, {1})


def test_rejects_bad_band() -> None:
    with pytest.raises(ValueError):
        ZoneMapper(top=0.8, bottom=0.2)
