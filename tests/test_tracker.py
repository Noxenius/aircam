from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from aircam.config import TrackingConfig
from aircam.tracker import PALM_LANDMARKS, Hand, HandTracker, pick_hand


class FakeLandmarker:
    """Returns one fixed 21-point hand, recording what it was asked to do."""

    def __init__(self, hands: int = 1) -> None:
        self.calls: list[int] = []
        self.shapes: list[tuple[int, int]] = []
        self._hands = hands

    def detect_for_video(self, image, timestamp_ms: int):
        self.calls.append(timestamp_ms)
        h, w = image.shape[:2]
        self.shapes.append((w, h))
        landmarks = [
            SimpleNamespace(x=0.10 + 0.01 * i, y=0.20 + 0.02 * i) for i in range(21)
        ]
        handedness = [[SimpleNamespace(category_name="Right", score=0.9)]]
        return SimpleNamespace(
            hand_landmarks=[landmarks] * self._hands,
            handedness=handedness * self._hands,
        )


class FakeMp:
    class ImageFormat:
        SRGB = "srgb"

    class Image:
        def __init__(self, image_format, data) -> None:
            self.image_format = image_format
            self.data = data

        @property
        def shape(self) -> tuple[int, ...]:
            return self.data.shape


def tracker(**overrides) -> tuple[HandTracker, FakeLandmarker]:
    # The long still-hand hold is tested on its own; the rest of the suite is
    # about the moving-hand window, so it starts off here.
    options = dict(smoothing=0.0, still_hold_frames=0)
    options.update(overrides)
    cfg = TrackingConfig(**options)
    tr = HandTracker(cfg, model_path="/nonexistent")
    landmarker = FakeLandmarker()
    tr._landmarker = landmarker
    tr._mp = FakeMp
    return tr, landmarker


def frame(width: int = 320, height: int = 240) -> np.ndarray:
    return np.zeros((height, width, 3), np.uint8)


def test_palm_height_is_the_mean_of_the_palm_landmarks() -> None:
    tr, _ = tracker()
    hands = tr.detect(frame(), 1.0)
    assert len(hands) == 1
    expected = sum(0.20 + 0.02 * i for i in PALM_LANDMARKS) / len(PALM_LANDMARKS)
    assert abs(hands[0].palm_y - expected) < 1e-6


def test_landmarks_can_be_skipped_for_the_input_path() -> None:
    tr, _ = tracker()
    hands = tr.detect(frame(), 1.0, landmarks=False)
    assert hands[0].landmarks == []
    assert hands[0].palm_y > 0.0


def test_landmarks_are_kept_for_the_preview() -> None:
    tr, _ = tracker()
    hands = tr.detect(frame(), 1.0, landmarks=True)
    assert len(hands[0].landmarks) == 21


def test_timestamps_are_strictly_increasing() -> None:
    tr, landmarker = tracker()
    tr.detect(frame(), 1.0)
    tr.detect(frame(), 1.0)
    assert landmarker.calls == [1000, 1001]


def test_large_frames_are_downscaled_before_inference() -> None:
    tr, _ = tracker(max_width=320)
    seen: list[tuple[int, int]] = []

    class RecordingMp(FakeMp):
        class Image(FakeMp.Image):
            def __init__(self, image_format, data) -> None:
                super().__init__(image_format, data)
                seen.append((data.shape[1], data.shape[0]))

    tr._mp = RecordingMp
    tr.detect(frame(1280, 720), 1.0)
    assert seen == [(320, 180)]


def test_small_frames_are_not_resized() -> None:
    tr, _ = tracker(max_width=640)
    seen: list[tuple[int, int]] = []

    class RecordingMp(FakeMp):
        class Image(FakeMp.Image):
            def __init__(self, image_format, data) -> None:
                super().__init__(image_format, data)
                seen.append((data.shape[1], data.shape[0]))

    tr._mp = RecordingMp
    tr.detect(frame(320, 240), 1.0)
    assert seen == [(320, 240)]


class EmptyLandmarker(FakeLandmarker):
    """Finds nothing until the frame arrives in a specific orientation."""

    def __init__(self, width: int, height: int, only_when: str) -> None:
        super().__init__()
        self.width = width
        self.height = height
        self.only_when = only_when

    def detect_for_video(self, image, timestamp_ms: int):
        h, w = image.shape[:2]
        orientation = "upright" if w >= h else "sideways"
        if orientation != self.only_when:
            self.calls.append(timestamp_ms)
            self.shapes.append((w, h))
            return SimpleNamespace(hand_landmarks=[], handedness=[])
        return super().detect_for_video(image, timestamp_ms)


def sideways_tracker(**overrides):
    # Padding is a separate retry with its own tests; turn it off here so the
    # call counts below describe the sideways passes only.
    options = dict(pad=0.0)
    options.update(overrides)
    tr, _ = tracker(**options)
    landmarker = EmptyLandmarker(320, 240, only_when="sideways")
    tr._landmarker = landmarker
    return tr, landmarker


def test_sideways_retry_finds_a_hand_the_upright_pass_missed() -> None:
    tr, landmarker = sideways_tracker()
    hands = tr.detect(frame(), 1.0)
    assert len(hands) == 1
    # Upright first, then one rotated retry.
    assert len(landmarker.calls) == 2
    assert landmarker.shapes[0] == (320, 240)
    assert landmarker.shapes[1] == (240, 320)


def test_sideways_retry_is_skipped_when_the_hand_is_already_visible() -> None:
    tr, landmarker = tracker()
    assert tr.detect(frame(), 1.0)
    assert len(landmarker.calls) == 1


def test_sideways_retry_backs_off_when_nothing_is_in_view() -> None:
    tr, landmarker = sideways_tracker()
    landmarker.only_when = "never"
    for i in range(12):
        tr.detect(frame(), 1.0 + i / 25)
    # The first frames try every rotation, then only every fourth frame does.
    assert len(landmarker.calls) < 12 * 3


def test_sideways_remembers_the_orientation_that_worked() -> None:
    tr, landmarker = sideways_tracker()
    tr.detect(frame(), 1.0)
    calls_after_first = len(landmarker.calls)
    assert calls_after_first == 2
    tr.detect(frame(), 1.1)
    # The remembered offset is tried first, so the second frame needs one pass.
    assert len(landmarker.calls) == calls_after_first + 1


def test_sideways_can_be_disabled_for_the_lowest_latency() -> None:
    tr, landmarker = sideways_tracker(sideways=False)
    assert tr.detect(frame(), 1.0) == []
    assert len(landmarker.calls) == 1


class PaddedLandmarker(FakeLandmarker):
    """Finds the hand only once the frame has a border around it."""

    def __init__(self) -> None:
        super().__init__()

    def detect_for_video(self, image, timestamp_ms: int):
        h, w = image.shape[:2]
        if w <= 320:
            self.calls.append(timestamp_ms)
            self.shapes.append((w, h))
            return SimpleNamespace(hand_landmarks=[], handedness=[])
        return FakeLandmarker.detect_for_video(self, image, timestamp_ms)


def test_a_cropped_hand_is_found_once_a_border_is_added() -> None:
    tr, _ = tracker(pad=0.2, sideways=False)
    landmarker = PaddedLandmarker()
    tr._landmarker = landmarker
    hands = tr.detect(frame(), 1.0)
    assert len(hands) == 1
    # Upright, then the same pass with a border: 320 -> 320 + 2 * 64.
    assert landmarker.shapes == [(320, 240), (448, 336)]
    # Coordinates are mapped back onto the unpadded frame.
    assert 0.0 <= hands[0].palm_y <= 1.0


def test_the_border_can_be_disabled() -> None:
    tr, _ = tracker(pad=0.0, sideways=False)
    landmarker = PaddedLandmarker()
    tr._landmarker = landmarker
    assert tr.detect(frame(), 1.0) == []
    assert landmarker.shapes == [(320, 240)]


def test_the_border_retry_backs_off_when_nothing_is_in_view() -> None:
    tr, _ = tracker(pad=0.2, sideways=False)
    landmarker = PaddedLandmarker()
    tr._landmarker = landmarker
    for i in range(16):
        tr.detect(frame(), 1.0 + i / 25)
    # One pass per frame plus the occasional padded retry, not two per frame.
    assert len(landmarker.shapes) < 16 * 2


def test_rotated_coordinates_map_back_to_the_original_frame() -> None:
    tr, _ = sideways_tracker()
    hands = tr.detect(frame(), 1.0)
    # The fake hand's palm sits at (0.188, 0.376) in the rotated frame; undoing
    # a 90 degree clockwise turn gives (y, 1 - x) in the original frame.
    assert abs(hands[0].palm_x - 0.376) < 1e-6
    assert abs(hands[0].palm_y - (1.0 - 0.188)) < 1e-6


def test_rotate_setting_turns_every_frame() -> None:
    tr, landmarker = tracker(rotate=90)
    tr.detect(frame(), 1.0)
    assert landmarker.shapes == [(240, 320)]


class BlindLandmarker(FakeLandmarker):
    """Sees the hand on the first frame, then loses it."""

    def __init__(self) -> None:
        super().__init__()
        self.blind = False

    def detect_for_video(self, image, timestamp_ms: int):
        if self.blind:
            self.calls.append(timestamp_ms)
            self.shapes.append(image.shape[:2][::-1])
            return SimpleNamespace(hand_landmarks=[], handedness=[])
        return super().detect_for_video(image, timestamp_ms)


def test_a_missed_hand_is_held_at_its_last_position() -> None:
    tr, _ = tracker(hold_frames=3)
    landmarker = BlindLandmarker()
    tr._landmarker = landmarker
    first = tr.detect(frame(), 1.0)
    assert first and not first[0].stale
    landmarker.blind = True
    held = tr.detect(frame(), 1.04)
    assert len(held) == 1
    assert held[0].stale is True
    assert held[0].palm_y == pytest.approx(first[0].palm_y)


def test_a_held_hand_is_dropped_after_the_hold_window() -> None:
    tr, _ = tracker(hold_frames=2, sideways=False)
    landmarker = BlindLandmarker()
    tr._landmarker = landmarker
    tr.detect(frame(), 1.0)
    landmarker.blind = True
    assert tr.detect(frame(), 1.04)
    assert tr.detect(frame(), 1.08)
    assert tr.detect(frame(), 1.12) == []


class MovingLandmarker(FakeLandmarker):
    """A hand that walks down the frame, then vanishes mid-flick."""

    def __init__(self, ys: list[float]) -> None:
        super().__init__()
        self.ys = ys
        self.index = 0
        self.blind = False

    def detect_for_video(self, image, timestamp_ms: int):
        if self.blind or self.index >= len(self.ys):
            self.calls.append(timestamp_ms)
            self.shapes.append(image.shape[:2][::-1])
            return SimpleNamespace(hand_landmarks=[], handedness=[])
        y = self.ys[self.index]
        self.index += 1
        self.calls.append(timestamp_ms)
        self.shapes.append(image.shape[:2][::-1])
        landmarks = [
            SimpleNamespace(x=0.10 + 0.01 * i, y=y + 0.01 * i) for i in range(21)
        ]
        handedness = [[SimpleNamespace(category_name="Right", score=0.9)]]
        return SimpleNamespace(hand_landmarks=[landmarks], handedness=handedness)


def test_a_flicking_hand_is_guessed_forward_instead_of_frozen() -> None:
    tr, _ = tracker(hold_frames=4, sideways=False, smoothing=0.0)
    landmarker = MovingLandmarker([0.30, 0.40, 0.50])
    tr._landmarker = landmarker
    first = tr.detect(frame(), 1.0)
    tr.detect(frame(), 1.04)
    last = tr.detect(frame(), 1.08)
    assert last[0].palm_y > first[0].palm_y
    landmarker.blind = True
    guessed = tr.detect(frame(), 1.12)
    assert len(guessed) == 1
    assert guessed[0].stale is True
    # It keeps travelling the way it was going, past the last seen height.
    assert guessed[0].palm_y > last[0].palm_y


def test_a_still_hand_is_not_guessed_forward() -> None:
    tr, _ = tracker(hold_frames=3, sideways=False, smoothing=0.0)
    landmarker = BlindLandmarker()
    tr._landmarker = landmarker
    first = tr.detect(frame(), 1.0)
    landmarker.blind = True
    guessed = tr.detect(frame(), 1.04)
    assert guessed[0].palm_y == pytest.approx(first[0].palm_y)


def test_the_guess_keeps_moving_for_every_missed_frame() -> None:
    # Motion wins over position: each missed frame advances the guess by the
    # hand's last step again, so a flick keeps travelling instead of stopping
    # at the height it was blurred at.
    tr, _ = tracker(hold_frames=4, sideways=False, smoothing=0.0)
    landmarker = MovingLandmarker([0.30, 0.40, 0.50])
    tr._landmarker = landmarker
    tr.detect(frame(), 1.0)
    mid = tr.detect(frame(), 1.04)
    last = tr.detect(frame(), 1.08)
    step = last[0].palm_y - mid[0].palm_y
    landmarker.blind = True
    ys = []
    for i in range(4):
        guessed = tr.detect(frame(), 1.12 + i * 0.04)
        assert len(guessed) == 1
        ys.append(guessed[0].palm_y)
    # Each frame adds another step, so the guess accelerates away from the last
    # seen position rather than repeating it.
    assert ys[0] == pytest.approx(last[0].palm_y + step)
    assert ys[1] == pytest.approx(last[0].palm_y + 2 * step)
    assert ys == sorted(ys)


def test_the_guess_does_not_depend_on_the_frame_interval() -> None:
    # The step is per frame, not per second, so a slow camera guesses the same
    # distance per missed frame as a fast one.
    def guess_after(dt: float) -> float:
        tr, _ = tracker(hold_frames=4, sideways=False, smoothing=0.0)
        landmarker = MovingLandmarker([0.30, 0.40, 0.50])
        tr._landmarker = landmarker
        tr.detect(frame(), 1.0)
        tr.detect(frame(), 1.0 + dt)
        tr.detect(frame(), 1.0 + 2 * dt)
        landmarker.blind = True
        return tr.detect(frame(), 1.0 + 3 * dt)[0].palm_y

    assert guess_after(0.04) == pytest.approx(guess_after(0.12))


def test_a_still_hand_is_held_much_longer_than_a_moving_one() -> None:
    # An idle hand resting low or at the edge of the frame is the one the
    # detector keeps losing, and freezing it cannot be wrong, so it is held far
    # longer than a flick that might have gone somewhere else.
    tr, _ = tracker(hold_frames=2, still_hold_frames=10, sideways=False)
    landmarker = BlindLandmarker()
    tr._landmarker = landmarker
    tr.detect(frame(), 1.0)
    landmarker.blind = True
    held = 0
    for i in range(12):
        if tr.detect(frame(), 1.04 + i * 0.04):
            held += 1
        else:
            break
    assert held == 10


def test_a_moving_hand_still_uses_the_short_window() -> None:
    tr, _ = tracker(hold_frames=2, still_hold_frames=10, sideways=False,
                    smoothing=0.0)
    landmarker = MovingLandmarker([0.30, 0.40, 0.50])
    tr._landmarker = landmarker
    tr.detect(frame(), 1.0)
    tr.detect(frame(), 1.04)
    tr.detect(frame(), 1.08)
    landmarker.blind = True
    held = 0
    for i in range(12):
        if tr.detect(frame(), 1.12 + i * 0.04):
            held += 1
        else:
            break
    assert held == 2


def test_ghosts_keep_the_last_known_hands_for_the_preview() -> None:
    tr, _ = tracker(hold_frames=0, sideways=False)
    landmarker = BlindLandmarker()
    tr._landmarker = landmarker
    tr.detect(frame(), 1.0)
    landmarker.blind = True
    # hold_frames=0 drops the hand from the input path immediately...
    assert tr.detect(frame(), 1.04) == []
    # ...but the preview can still draw where it was believed to be.
    ghosts = tr.ghosts()
    assert len(ghosts) == 1
    assert ghosts[0].stale is True
    assert ghosts[0].palm_y > 0.0


def test_a_held_hand_keeps_the_row_it_was_holding() -> None:
    # A hand the model dropped mid-gesture still owns the higher row: height
    # decides, so a lower fresh hand cannot take it over.
    stale = Hand(palm_x=0.5, palm_y=0.05, scale=0.2, landmarks=[], label="left",
                 score=0.9, stale=True)
    real = Hand(palm_x=0.5, palm_y=0.30, scale=0.2, landmarks=[], label="right",
                score=0.9)
    assert pick_hand([stale, real]) is stale


def test_a_weak_hand_does_not_win_over_a_solid_one() -> None:
    weak = Hand(palm_x=0.5, palm_y=0.05, scale=0.01, landmarks=[], label="left",
                score=0.9, weak=True)
    solid = Hand(palm_x=0.5, palm_y=0.30, scale=0.2, landmarks=[], label="right",
                 score=0.9)
    assert pick_hand([weak, solid]) is solid


def test_height_decides_between_a_prediction_and_a_tracked_hand() -> None:
    # Height is the primary key: the higher hand wins whether flow is following
    # it or it is only predicted, so a crossing cannot hand the row to the lower
    # hand.
    predicted = Hand(palm_x=0.5, palm_y=0.05, scale=0.2, landmarks=[],
                     label="left", score=0.9, stale=True)
    tracked = Hand(palm_x=0.5, palm_y=0.30, scale=0.2, landmarks=[],
                   label="right", score=0.9, stale=True, motion=True)
    assert pick_hand([predicted, tracked]) is predicted


def test_a_flow_tracked_hand_still_wins_on_height() -> None:
    # Flow is an observation of that hand, not a guess, so a raised hand the
    # landmark model briefly dropped keeps the row above a lower fresh hand.
    tracked = Hand(palm_x=0.5, palm_y=0.05, scale=0.2, landmarks=[],
                   label="left", score=0.9, stale=True, motion=True)
    fresh = Hand(palm_x=0.5, palm_y=0.30, scale=0.2, landmarks=[],
                 label="right", score=0.9)
    assert pick_hand([tracked, fresh]) is tracked


def test_a_higher_prediction_still_wins_over_a_lower_fresh_hand() -> None:
    predicted = Hand(palm_x=0.5, palm_y=0.05, scale=0.2, landmarks=[],
                     label="left", score=0.9, stale=True)
    fresh = Hand(palm_x=0.5, palm_y=0.30, scale=0.2, landmarks=[],
                 label="right", score=0.9)
    assert pick_hand([predicted, fresh]) is predicted


def test_the_higher_hand_keeps_the_row_through_a_crossing() -> None:
    # The crossing case: the raised hand is briefly dropped exactly as it passes
    # the other one. The lower fresh hand must not take the row.
    raised = Hand(palm_x=0.25, palm_y=0.20, scale=0.2, landmarks=[],
                  label="left", score=0.9, stale=True)
    lower = Hand(palm_x=0.75, palm_y=0.80, scale=0.2, landmarks=[],
                 label="right", score=0.9)
    assert pick_hand([lower, raised]) is raised


def test_the_highest_hand_wins_in_rows_mode() -> None:
    low = Hand(palm_x=0.2, palm_y=0.8, scale=0.2, landmarks=[], label="left", score=0.9)
    high = Hand(palm_x=0.8, palm_y=0.2, scale=0.2, landmarks=[], label="right", score=0.9)
    assert pick_hand([low, high]) is high


def test_fast_motion_bypasses_smoothing() -> None:
    tr, _ = tracker(smoothing=0.5, fast_motion=0.05)
    tr._smoothed["hand"] = (0.5, 0.9)
    assert tr._smooth("hand", 0.5, 0.2) == (0.5, 0.2)
    # A small step is still smoothed.
    assert tr._smooth("hand", 0.5, 0.25) == pytest.approx((0.5, 0.225))


def test_slow_motion_is_still_smoothed() -> None:
    tr, _ = tracker(smoothing=0.5, fast_motion=0.5)
    tr._smoothed["hand"] = (0.5, 0.9)
    assert tr._smooth("hand", 0.5, 0.8) == pytest.approx((0.5, 0.85))


def test_a_tiny_hand_is_kept_but_flagged_weak() -> None:
    tr, _ = tracker(min_hand_scale=0.9)
    hands = tr.detect(frame(), 1.0)
    assert len(hands) == 1
    assert hands[0].weak is True


class PartialLandmarker(FakeLandmarker):
    """A hand-shaped thing with only a few joints placed."""

    def __init__(self, present: int) -> None:
        super().__init__()
        self._present = present

    def detect_for_video(self, image, timestamp_ms: int):
        self.calls.append(timestamp_ms)
        self.shapes.append(image.shape[:2][::-1])
        landmarks = [
            SimpleNamespace(
                x=0.10 + 0.01 * i,
                y=0.20 + 0.02 * i,
                presence=0.9 if i < self._present else 0.05,
                visibility=0.9 if i < self._present else 0.05,
            )
            for i in range(21)
        ]
        handedness = [[SimpleNamespace(category_name="Right", score=0.9)]]
        return SimpleNamespace(hand_landmarks=[landmarks], handedness=handedness)


def test_a_detection_with_few_joints_is_kept_but_flagged_weak() -> None:
    # A chair edge or a sleeve can be reported as a hand with only a few points
    # placed. It is drawn, but it must not win over a real hand.
    tr, _ = tracker(min_joints=0.5)
    tr._landmarker = PartialLandmarker(present=6)
    hands = tr.detect(frame(), 1.0)
    assert len(hands) == 1
    assert hands[0].weak is True


def test_a_hand_with_most_joints_is_not_weak() -> None:
    tr, _ = tracker(min_joints=0.5)
    tr._landmarker = PartialLandmarker(present=18)
    hands = tr.detect(frame(), 1.0)
    assert len(hands) == 1
    assert hands[0].weak is False


def test_the_joint_threshold_can_be_disabled() -> None:
    tr, _ = tracker(min_joints=0.0)
    tr._landmarker = PartialLandmarker(present=1)
    hands = tr.detect(frame(), 1.0)
    assert hands[0].weak is False


class FakeMotion:
    """Stands in for HandMotion, returning a scripted flow per frame."""

    def __init__(self, flow: dict | None = None) -> None:
        self.flow = flow or {}
        self.seeds: list[tuple[str, float, float]] = []
        self.retained: list[set[str]] = []
        self.updated = 0
        self.reset_called = False

    def update(self, image):
        self.updated += 1
        return self.flow

    def seed(self, key, x, y, scale):
        self.seeds.append((key, x, y))

    def retain(self, keys):
        self.retained.append(set(keys))

    def reset(self):
        self.reset_called = True
        self.flow = {}


def test_flow_follows_a_hand_the_model_missed() -> None:
    # The landmark model drops the hand, but the pixels around its last palm
    # moved: the guess follows the observed flow instead of a blind step.
    tr, _ = tracker(hold_frames=3, sideways=False)
    landmarker = BlindLandmarker()
    tr._landmarker = landmarker
    motion = FakeMotion()
    tr._motion = motion
    first = tr.detect(frame(), 1.0)
    assert motion.seeds and motion.seeds[0][0] == "right"
    landmarker.blind = True
    motion.flow = {"right": SimpleNamespace(dx=0.0, dy=0.10, support=9)}
    held = tr.detect(frame(), 1.04)
    assert len(held) == 1
    assert held[0].stale is True
    assert held[0].motion is True
    assert held[0].palm_y == pytest.approx(first[0].palm_y + 0.10)


def test_a_confident_zero_flow_stops_a_stale_velocity() -> None:
    # Observed stillness must win over the last step, or a hand that stopped
    # would keep being predicted forward.
    tr, _ = tracker(hold_frames=3, sideways=False, smoothing=0.0)
    landmarker = MovingLandmarker([0.30, 0.50])
    tr._landmarker = landmarker
    motion = FakeMotion()
    tr._motion = motion
    tr.detect(frame(), 1.0)
    last = tr.detect(frame(), 1.04)
    landmarker.blind = True
    motion.flow = {"right": SimpleNamespace(dx=0.0, dy=0.0, support=9)}
    held = tr.detect(frame(), 1.08)
    assert held[0].palm_y == pytest.approx(last[0].palm_y)


def test_without_flow_the_blind_step_is_used() -> None:
    tr, _ = tracker(hold_frames=3, sideways=False, smoothing=0.0)
    landmarker = MovingLandmarker([0.30, 0.50])
    tr._landmarker = landmarker
    motion = FakeMotion()
    tr._motion = motion
    tr.detect(frame(), 1.0)
    last = tr.detect(frame(), 1.04)
    landmarker.blind = True
    held = tr.detect(frame(), 1.08)
    assert held[0].motion is False
    assert held[0].palm_y > last[0].palm_y


def test_motion_can_be_disabled() -> None:
    tr, _ = tracker(motion=False)
    assert tr._motion is None
    tr.detect(frame(), 1.0)


def test_reset_clears_the_flow_tracker() -> None:
    tr, _ = tracker()
    motion = FakeMotion()
    tr._motion = motion
    tr.detect(frame(), 1.0)
    tr.reset()
    assert motion.reset_called is True


class CrossingLandmarker(FakeLandmarker):
    """Two hands that swap heights and whose labels swap with them."""

    def __init__(self, frames: list[list[tuple[str, float, float]]]) -> None:
        super().__init__()
        self.frames = frames
        self.index = 0

    def detect_for_video(self, image, timestamp_ms: int):
        self.calls.append(timestamp_ms)
        self.shapes.append(image.shape[:2][::-1])
        if self.index >= len(self.frames):
            return SimpleNamespace(hand_landmarks=[], handedness=[])
        spec = self.frames[self.index]
        self.index += 1
        landmarks = []
        handedness = []
        for label, x, y in spec:
            landmarks.append([
                SimpleNamespace(x=x + 0.002 * i, y=y + 0.002 * i) for i in range(21)
            ])
            handedness.append([SimpleNamespace(category_name=label.title(), score=0.9)])
        return SimpleNamespace(hand_landmarks=landmarks, handedness=handedness)


def test_labels_do_not_swap_when_the_hands_cross_heights() -> None:
    # The left hand rises past the right one and MediaPipe relabels them. The
    # per-label history must keep following the same physical hand, or the
    # hand that was being tracked jumps to the other one's position.
    tr, _ = tracker(sideways=False, motion=False)
    landmarker = CrossingLandmarker([
        [("left", 0.25, 0.70), ("right", 0.75, 0.30)],
        # Crossed: the hand at x=0.25 is now higher but is reported "right".
        [("right", 0.25, 0.20), ("left", 0.75, 0.80)],
    ])
    tr._landmarker = landmarker
    first = tr.detect(frame(), 1.0)
    left_first = next(h for h in first if h.label == "left")
    second = tr.detect(frame(), 1.04)
    left_second = next(h for h in second if h.label == "left")
    # Same physical hand: it stayed on the left and rose, instead of jumping
    # across the frame to the other hand's position.
    assert left_second.palm_x == pytest.approx(left_first.palm_x, abs=0.05)
    assert left_second.palm_y < left_first.palm_y


def test_the_higher_hand_keeps_its_own_history_through_a_crossing() -> None:
    tr, _ = tracker(sideways=False, motion=False)
    landmarker = CrossingLandmarker([
        [("left", 0.25, 0.70), ("right", 0.75, 0.30)],
        [("right", 0.25, 0.20), ("left", 0.75, 0.80)],
    ])
    tr._landmarker = landmarker
    tr.detect(frame(), 1.0)
    tr.detect(frame(), 1.04)
    # The right label still belongs to the hand on the right, now the low one.
    previous_right = tr._last_hand["right"]
    assert previous_right.palm_x > 0.5
    assert previous_right.palm_y > 0.5


def test_a_crossing_does_not_release_the_hand_that_was_lost() -> None:
    # The top hand drops out right after the crossing: the hold-over must
    # continue from that hand's own last position, not the other one's.
    tr, _ = tracker(sideways=False, motion=False, hold_frames=3,
                    still_hold_frames=3)
    landmarker = CrossingLandmarker([
        [("left", 0.25, 0.70), ("right", 0.75, 0.30)],
        [("right", 0.25, 0.20), ("left", 0.75, 0.80)],
    ])
    tr._landmarker = landmarker
    tr.detect(frame(), 1.0)
    tr.detect(frame(), 1.04)
    held = tr.detect(frame(), 1.08)
    assert len(held) == 2
    assert all(h.stale for h in held)
    left = next(h for h in held if h.label == "left")
    right = next(h for h in held if h.label == "right")
    assert left.palm_x < 0.5
    assert right.palm_x > 0.5


def test_unrotate_round_trips_through_rotate() -> None:
    """A pixel rotated and mapped back must land where it started."""

    width, height = 40, 20
    for degrees in (0, 90, 180, 270):
        image = np.zeros((height, width, 3), np.uint8)
        px, py = 3, 17
        image[py, px] = 255
        rotated = HandTracker._rotate(image, degrees)
        ys, xs = np.nonzero(rotated[:, :, 0])
        nx = (xs[0] + 0.5) / rotated.shape[1]
        ny = (ys[0] + 0.5) / rotated.shape[0]
        bx, by = HandTracker._unrotate(nx, ny, degrees)
        assert abs(bx - (px + 0.5) / width) < 1e-9
        assert abs(by - (py + 0.5) / height) < 1e-9
