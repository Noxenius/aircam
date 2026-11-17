from __future__ import annotations

import numpy as np
import pytest

from aircam.config import SideConfig
from aircam.side import SideBlob, SideTracker, pick_blob


def frame(value: int = 0, size: tuple[int, int] = (96, 128)) -> np.ndarray:
    return np.full((size[0], size[1], 3), value, np.uint8)


def with_blob(y0: int, y1: int, value: int = 255,
              size: tuple[int, int] = (96, 128)) -> np.ndarray:
    img = frame(0, size)
    img[y0:y1, 20:100] = value
    return img


def tracker(**kwargs) -> SideTracker:
    base = dict(threshold=20, min_area=0.001, blur=0, dilate=0, hold_frames=3)
    base.update(kwargs)
    return SideTracker(SideConfig(**base))


def test_the_first_frame_has_no_motion() -> None:
    tr = tracker()
    assert tr.detect(frame()) == []


def test_a_moving_blob_is_reported_at_its_height() -> None:
    tr = tracker()
    tr.detect(frame())
    blobs = tr.detect(with_blob(10, 40))
    assert blobs
    assert blobs[0].y == pytest.approx((10 + 40) / 2 / 96, abs=0.02)


def test_anything_that_moves_counts_as_input() -> None:
    # No hand, no landmarks: a moving region is all the side tab needs.
    tr = tracker()
    tr.detect(frame())
    blobs = tr.detect(with_blob(50, 80))
    assert len(blobs) == 1
    assert not blobs[0].stale


def test_a_stopped_blob_keeps_its_height_held() -> None:
    tr = tracker(hold_frames=3)
    tr.detect(frame())
    moving = tr.detect(with_blob(10, 40))
    assert moving and not moving[0].stale
    # The frame after the movement still differs from it, so the blob shows up
    # once more; after that nothing moves and the height is held, flagged
    # stale, so the key stays down.
    assert tr.detect(frame())
    held = tr.detect(frame())
    assert len(held) == 1
    assert held[0].stale
    assert held[0].y == pytest.approx(moving[0].y)


def test_the_hold_expires() -> None:
    tr = tracker(hold_frames=2)
    tr.detect(frame())
    tr.detect(with_blob(10, 40))
    assert tr.detect(frame())      # still differs from the blob frame
    assert tr.detect(frame())      # held, miss 1
    assert tr.detect(frame())      # held, miss 2
    assert tr.detect(frame()) == []  # miss 3 > hold_frames


def test_the_hold_is_tracked_per_blob() -> None:
    # A still hand at the top must keep its height while the other hand keeps
    # moving below it: the hold cannot be a single frame-wide flag.
    def two(bottom: int) -> np.ndarray:
        img = frame()
        img[4:20, 20:100] = 255
        img[bottom:bottom + 16, 20:100] = 255
        return img

    tr = tracker(hold_frames=3)
    tr.detect(frame())
    tr.detect(two(70))
    # Only the lower region moves now; the top one is unchanged.
    blobs = tr.detect(two(74))
    top = blobs[0]
    assert top.stale
    assert top.y == pytest.approx(12 / 96, abs=0.02)
    assert any(not blob.stale and blob.y > 0.5 for blob in blobs)
    assert pick_blob(blobs) is top


def test_tiny_movement_is_ignored() -> None:
    tr = tracker(min_area=0.2)
    tr.detect(frame())
    # A blob far smaller than the configured area fraction.
    assert tr.detect(with_blob(10, 12)) == []


def test_pick_blob_takes_the_highest_moving_blob() -> None:
    low = SideBlob(x=0.5, y=0.8, width=0.2, height=0.1, area=0.02)
    high = SideBlob(x=0.5, y=0.2, width=0.2, height=0.1, area=0.02)
    assert pick_blob([low, high]) is high


def test_pick_blob_keeps_the_held_top_blob_over_a_moving_lower_one() -> None:
    # Height decides first: a hand resting at the top keeps its key even while
    # the other hand is still moving below it.
    held = SideBlob(x=0.5, y=0.1, width=0.2, height=0.1, area=0.02, stale=True)
    moving = SideBlob(x=0.5, y=0.4, width=0.2, height=0.1, area=0.02)
    assert pick_blob([held, moving]) is held


def test_pick_blob_prefers_movement_when_both_are_at_the_same_height() -> None:
    held = SideBlob(x=0.5, y=0.4, width=0.2, height=0.1, area=0.02, stale=True)
    moving = SideBlob(x=0.5, y=0.4, width=0.2, height=0.1, area=0.02)
    assert pick_blob([held, moving]) is moving


def test_pick_blob_with_nothing() -> None:
    assert pick_blob([]) is None


def test_reset_forgets_the_history() -> None:
    tr = tracker()
    tr.detect(frame())
    tr.detect(with_blob(10, 40))
    tr.reset()
    assert tr.last is None
    assert tr.detect(with_blob(10, 40)) == []


def test_blur_and_dilate_are_optional() -> None:
    tr = tracker(blur=5, dilate=2)
    tr.detect(frame())
    blobs = tr.detect(with_blob(10, 40))
    assert blobs


def test_even_blur_is_rounded_up() -> None:
    cfg = SideConfig(blur=4)
    assert cfg.blur == 5
