from __future__ import annotations

import pytest

from aircam.mapper import ZoneMapper, diff_keys


def mapper(**kwargs) -> ZoneMapper:
    base = dict(count=6, top=0.0, bottom=1.0, hysteresis=0.0, release_delay=0.0, min_dwell=0.0)
    base.update(kwargs)
    return ZoneMapper(**base)


def test_raw_zone_splits_the_band_evenly() -> None:
    m = mapper()
    assert m.raw_zone(0.0) == 0
    assert m.raw_zone(0.16) == 0
    assert m.raw_zone(0.17) == 1
    assert m.raw_zone(0.5) == 3
    assert m.raw_zone(1.0) == 5


def test_outside_the_band_clamps_to_the_nearest_row() -> None:
    m = mapper(top=0.2, bottom=0.8)
    assert m.raw_zone(0.1) == 0
    assert m.raw_zone(0.9) == 5
    assert m.raw_zone(0.5) == 3


def test_clamping_can_be_disabled() -> None:
    m = mapper(top=0.2, bottom=0.8, clamp=False)
    assert m.raw_zone(0.1) is None
    assert m.raw_zone(0.9) is None
    assert m.raw_zone(0.5) == 3


def test_reaching_past_the_last_row_keeps_its_key() -> None:
    m = mapper(top=0.2, bottom=0.8)
    assert m.update(0.75, 0.0) == {5}
    # Past the bottom of the band: the last row stays held, no gap.
    assert m.update(0.99, 0.1) == {5}
    assert m.update(1.0, 0.2) == {5}


def test_zone_bounds_are_contiguous() -> None:
    m = mapper(top=0.1, bottom=0.9)
    for index in range(5):
        assert m.zone_bounds(index)[1] == pytest.approx(m.zone_bounds(index + 1)[0])


def test_update_holds_exactly_one_zone() -> None:
    m = mapper()
    assert m.update(0.05, 0.0) == {0}
    assert m.update(0.95, 0.1) == {5}


def test_hand_loss_releases_after_grace() -> None:
    m = mapper(lost_grace=0.1)
    assert m.update(0.5, 1.0) == {3}
    assert m.update(None, 1.05) == {3}
    assert m.update(None, 1.3) == set()


def test_release_delay_keeps_the_old_zone_held() -> None:
    m = mapper(release_delay=0.05)
    assert m.update(0.05, 0.0) == {0}
    assert m.update(0.95, 0.02) == {0, 5}
    assert m.update(0.95, 0.2) == {5}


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
