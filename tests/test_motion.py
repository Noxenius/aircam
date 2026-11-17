from __future__ import annotations

import cv2
import numpy as np
import pytest

from aircam.motion import HandMotion, Motion


def blank(width: int = 320, height: int = 240) -> np.ndarray:
    return np.zeros((height, width, 3), np.uint8)


def palm_frame(dx: int = 0, dy: int = 0, cx: int = 160, cy: int = 120,
               radius: int = 45, width: int = 320, height: int = 240,
               seed: int = 7) -> np.ndarray:
    """A deterministic textured disc on black, shifted by whole pixels."""

    rng = np.random.default_rng(seed)
    texture = rng.integers(40, 256, (height, width), dtype=np.uint8)
    texture = cv2.GaussianBlur(texture, (3, 3), 0)
    mask = np.zeros((height, width), np.uint8)
    cv2.circle(mask, (cx, cy), radius, 255, -1)
    gray = np.where(mask > 0, texture, 0).astype(np.uint8)
    if dx or dy:
        gray = cv2.warpAffine(
            gray, np.float32([[1, 0, dx], [0, 1, dy]]), (width, height),
            flags=cv2.INTER_LINEAR, borderValue=0,
        )
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def seeded(frame: np.ndarray | None = None) -> tuple[HandMotion, np.ndarray]:
    motion = HandMotion()
    image = palm_frame() if frame is None else frame
    assert motion.update(image) == {}
    motion.seed("right", 0.5, 0.5, 0.35)
    return motion, image


def test_motion_is_a_dataclass_with_the_documented_fields() -> None:
    motion = Motion(0.1, -0.2, 9)
    assert (motion.dx, motion.dy, motion.support) == (0.1, -0.2, 9)


def test_a_patch_moving_down_reports_downward_flow() -> None:
    motion, _ = seeded()
    result = motion.update(palm_frame(dy=8))
    assert set(result) == {"right"}
    flow = result["right"]
    assert flow.dy == pytest.approx(8 / 240, abs=0.01)
    assert abs(flow.dx) < 0.01
    assert flow.support >= 4


def test_reversal_reports_upward_flow_after_a_downward_step() -> None:
    motion, _ = seeded()
    down = motion.update(palm_frame(dy=8))
    assert down["right"].dy > 0.0
    up = motion.update(palm_frame(dy=-8))
    assert up["right"].dy == pytest.approx(-16 / 240, abs=0.015)
    assert up["right"].support >= 4


def test_stationary_is_a_confident_zero_not_a_missing_result() -> None:
    motion, _ = seeded()
    result = motion.update(palm_frame())
    assert set(result) == {"right"}
    assert (result["right"].dx, result["right"].dy) == (0.0, 0.0)
    assert result["right"].support >= 4


def test_blank_frame_drops_the_track_and_does_not_reacquire() -> None:
    motion, _ = seeded()
    assert motion.update(blank()) == {}
    # Even when the patch comes back, there is no stale track to revive.
    assert motion.update(palm_frame()) == {}


def test_seeding_a_blank_patch_fails_safely() -> None:
    motion = HandMotion()
    motion.update(blank())
    motion.seed("right", 0.5, 0.5, 0.35)
    assert motion.update(palm_frame(dy=8)) == {}


def test_a_distant_moving_object_does_not_hijack_the_seeded_hand() -> None:
    first = palm_frame()
    cv2.circle(first, (20, 20), 14, (255, 255, 255), -1)
    motion, _ = seeded(first)
    moved = palm_frame()
    cv2.circle(moved, (20, 80), 14, (255, 255, 255), -1)
    result = motion.update(moved)
    assert set(result) == {"right"}
    # Only the stationary palm was seeded, so the far object contributes nothing.
    assert abs(result["right"].dx) < 0.01
    assert abs(result["right"].dy) < 0.01


def test_a_patch_jumping_far_beyond_the_cap_is_rejected() -> None:
    motion, _ = seeded()
    # 100 px is 0.42 of the frame height, past the 0.35 normalised cap.
    assert motion.update(palm_frame(dy=100)) == {}


def test_seeding_before_the_first_update_is_a_safe_no_op() -> None:
    motion = HandMotion()
    motion.seed("right", 0.5, 0.5, 0.35)
    assert motion.update(palm_frame(dy=8)) == {}


def test_only_seeded_keys_produce_motion_and_retain_discards_others() -> None:
    motion = HandMotion()
    motion.update(palm_frame())
    motion.seed("left", 0.3, 0.5, 0.35)
    motion.seed("right", 0.7, 0.5, 0.35)
    result = motion.update(palm_frame(dy=8))
    assert set(result) == {"left", "right"}
    motion.retain({"right"})
    result = motion.update(palm_frame(dy=8))
    assert set(result) == {"right"}


def test_reset_forgets_frames_and_features() -> None:
    motion, _ = seeded()
    motion.reset()
    assert motion.update(palm_frame(dy=8)) == {}


def test_a_frame_resize_drops_tracks_instead_of_mixing_scales() -> None:
    motion, _ = seeded()
    larger = cv2.resize(palm_frame(dy=8), (640, 480), interpolation=cv2.INTER_LINEAR)
    assert motion.update(larger) == {}
    # The new size is now the baseline, but the old features were discarded.
    assert motion.update(palm_frame(dy=8)) == {}


def test_the_stored_frame_does_not_alias_a_reused_camera_buffer() -> None:
    motion, image = seeded()
    stored = motion._gray.copy()
    image[:] = 0
    assert np.array_equal(motion._gray, stored)
    assert not np.shares_memory(motion._gray, image)
    assert motion._gray.flags.c_contiguous
    # A fresh frame still tracks normally after the old buffer was clobbered.
    assert motion.update(palm_frame(dy=8))["right"].support >= 4
