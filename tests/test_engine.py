from __future__ import annotations

import numpy as np
import pytest

from aircam import keymap
from aircam.camera import CameraError, Frame
from aircam.config import Config
from aircam.engine import (
    CALIBRATE_KEY,
    CONTROL_KEYS,
    SKELETON_KEY,
    TAB_KEY,
    Calibration,
    Engine,
    PAUSE_KEYS,
    QUIT_KEYS,
    SEGATOOLS_IR_KEYS,
    SEGATOOLS_SLIDER_KEYS,
)
from aircam.output import DryRunKeyboard
from aircam.tracker import Hand


class FakeCamera:
    def __init__(self, heights: list[float | None], fps: float = 60.0) -> None:
        self.heights = heights
        self.fps = fps
        self.opened = False
        self.closed = False
        self._index = 0
        self._ts = 100.0

    def open(self):
        self.opened = True
        return self

    def read(self):
        if self._index >= len(self.heights):
            return None
        self._index += 1
        self._ts += 1.0 / self.fps
        image = np.zeros((48, 64, 3), np.uint8)
        return Frame(image, self._index, self._ts, 64, 48)

    def close(self):
        self.closed = True


class FakeTracker:
    def __init__(self, camera: FakeCamera) -> None:
        self.camera = camera
        self.opened = False
        self.closed = False
        self.seen: list[float] = []

    def open(self):
        self.opened = True
        return self

    def detect(self, image, timestamp, landmarks=True):
        height = self.camera.heights[self.camera._index - 1]
        if height is None:
            return []
        self.seen.append(timestamp)
        hand = Hand(
            palm_x=0.5,
            palm_y=height,
            scale=0.2,
            landmarks=[(0.4, height)] * 21,
            label="right",
            score=0.9,
        )
        return [hand]

    def reset(self) -> None:
        self.seen.clear()

    def close(self):
        self.closed = True


class FakePreview:
    """Stands in for the OpenCV window and hands back a scripted key press."""

    def __init__(self, key: str | None = None) -> None:
        self.key = key

    def show(self, image):
        from aircam.preview import PreviewResult

        key, self.key = self.key, None
        return PreviewResult(open=True, key=key)

    def poll(self):
        from aircam.preview import PreviewResult

        key, self.key = self.key, None
        return PreviewResult(open=True, key=key)


def make_engine(heights: list[float | None], **cfg_overrides):
    cfg = Config()
    cfg.output.backend = "dry-run"
    cfg.ui.preview = False
    cfg.zones.top = 0.0
    cfg.zones.bottom = 1.0
    cfg.zones.hysteresis = 0.0
    cfg.zones.min_dwell_ms = 0
    cfg.zones.release_delay_ms = 0
    for key, value in cfg_overrides.items():
        setattr(cfg.zones, key, value)
    camera = FakeCamera(heights)
    tracker = FakeTracker(camera)
    backend = DryRunKeyboard()
    engine = Engine(cfg, preview=False, backend=backend, camera=camera, tracker=tracker)
    return engine, backend, camera, tracker


def test_engine_holds_the_key_for_the_matching_zone() -> None:
    engine, backend, camera, tracker = make_engine([0.05] * 10)
    assert engine.run() == 0
    assert camera.opened and camera.closed
    assert tracker.opened and tracker.closed
    assert backend.held == set()
    presses = [entry for entry in backend.log if entry[0] == "press"]
    releases = [entry for entry in backend.log if entry[0] == "release"]
    assert [entry[1] for entry in presses] == [keymap.key_code("b")]
    assert [entry[1] for entry in releases] == [keymap.key_code("b")]


def test_engine_switches_keys_as_the_hand_moves() -> None:
    heights = [0.02] * 5 + [0.9] * 5
    engine, backend, _, _ = make_engine(heights)
    assert engine.run() == 0
    presses = [entry[1] for entry in backend.log if entry[0] == "press"]
    assert presses == [keymap.key_code("b"), keymap.key_code("x")]


def test_engine_without_a_hand_presses_nothing() -> None:
    engine, backend, _, _ = make_engine([None] * 5)
    assert engine.run() == 0
    assert backend.log == []


class FakeRowsTwoHandTracker:
    """Two hands in rows mode; the higher one must drive the zone."""

    def __init__(self, camera: FakeCamera, left: list[float | None],
                 right: list[float | None]) -> None:
        self.camera = camera
        self.left = left
        self.right = right
        self.opened = False
        self.closed = False

    def open(self):
        self.opened = True
        return self

    def detect(self, image, timestamp, landmarks=True):
        index = self.camera._index - 1
        hands = []
        for label, heights, x in (("left", self.left, 0.75), ("right", self.right, 0.25)):
            y = heights[index]
            if y is None:
                continue
            hands.append(
                Hand(palm_x=x, palm_y=y, scale=0.2, landmarks=[(x, y)] * 21,
                     label=label, score=0.9)
            )
        return hands

    def reset(self) -> None:
        pass

    def close(self):
        self.closed = True


def make_rows_two_hand_engine(left: list[float | None], right: list[float | None],
                              top: float = 0.0, bottom: float = 1.0):
    cfg = Config()
    cfg.output.backend = "dry-run"
    cfg.ui.preview = False
    cfg.zones.top = top
    cfg.zones.bottom = bottom
    cfg.zones.hysteresis = 0.0
    cfg.zones.min_dwell_ms = 0
    cfg.zones.release_delay_ms = 0
    camera = FakeCamera([0.0] * len(left))
    tracker = FakeRowsTwoHandTracker(camera, left, right)
    backend = DryRunKeyboard()
    engine = Engine(cfg, preview=False, backend=backend, camera=camera, tracker=tracker)
    return engine, backend


def test_rows_mode_lets_the_higher_hand_drive() -> None:
    # The left hand sits in the last row, the right one in the first.
    engine, backend = make_rows_two_hand_engine([0.95] * 4, [0.05] * 4)
    assert engine.run() == 0
    presses = [entry[1] for entry in backend.log if entry[0] == "press"]
    assert presses == [keymap.key_code("b")]


def test_rows_mode_follows_the_higher_hand_as_it_changes() -> None:
    # The left hand starts in the top row, then the right hand takes over one
    # row lower while the left drops to the bottom.
    engine, backend = make_rows_two_hand_engine(
        [0.05] * 4 + [0.95] * 4,
        [0.95] * 4 + [0.30] * 4,
    )
    assert engine.run() == 0
    presses = [entry[1] for entry in backend.log if entry[0] == "press"]
    assert presses == [keymap.key_code("b"), keymap.key_code("n")]


def test_rows_mode_releases_in_the_bottom_dead_zone() -> None:
    # Below the last tile there is a dead zone with no tiles: the key releases
    # instead of being pinned to the nearest row.
    engine, backend = make_rows_two_hand_engine([0.99] * 5, [0.99] * 5)
    assert engine.run() == 0
    presses = [entry[1] for entry in backend.log if entry[0] == "press"]
    assert presses == []
    assert backend.held == set()


def test_rows_mode_holds_the_fourth_row_at_the_band_edge() -> None:
    # The reported row-4 bug: a hand at the bottom of a 0.06..0.94 band must
    # stay in row 4, not fall out of range.
    engine, backend = make_rows_two_hand_engine(
        [0.72] * 4, [0.95] * 4, top=0.06, bottom=0.94
    )
    assert engine.run() == 0
    presses = [entry[1] for entry in backend.log if entry[0] == "press"]
    assert presses == [keymap.key_code("z")]


def test_rows_mode_keeps_following_a_raised_hand_after_it_crosses() -> None:
    # The left hand rises past the right one and the landmark model drops it on
    # the frame it crosses, leaving only a flow-tracked guess. The row must stay
    # with that higher hand instead of snapping back to the lower fresh one.
    class CrossingTracker:
        def __init__(self) -> None:
            self.opened = False
            self.closed = False
            self.frames = 0

        def open(self):
            self.opened = True
            return self

        def detect(self, image, timestamp, landmarks=True):
            self.frames += 1
            if self.frames <= 3:
                return [
                    Hand(palm_x=0.25, palm_y=0.90, scale=0.2,
                         landmarks=[], label="left", score=0.9),
                    Hand(palm_x=0.75, palm_y=0.40, scale=0.2,
                         landmarks=[], label="right", score=0.9),
                ]
            return [
                Hand(palm_x=0.25, palm_y=0.10, scale=0.2, landmarks=[],
                     label="left", score=0.9, stale=True, motion=True),
                Hand(palm_x=0.75, palm_y=0.40, scale=0.2,
                     landmarks=[], label="right", score=0.9),
            ]

        def reset(self) -> None:
            pass

        def close(self):
            self.closed = True

    cfg = Config()
    cfg.output.backend = "dry-run"
    cfg.ui.preview = False
    cfg.zones.top = 0.0
    cfg.zones.bottom = 1.0
    cfg.zones.hysteresis = 0.0
    cfg.zones.min_dwell_ms = 0
    cfg.zones.release_delay_ms = 0
    camera = FakeCamera([0.0] * 6)
    backend = DryRunKeyboard()
    engine = Engine(cfg, preview=False, backend=backend, camera=camera,
                    tracker=CrossingTracker())
    assert engine.run() == 0
    presses = [entry[1] for entry in backend.log if entry[0] == "press"]
    # Row 3 for the right hand, then row 1 once the left hand is up there.
    assert presses == [keymap.key_code("c"), keymap.key_code("b")]
    assert backend.held == set()


def test_rows_mode_never_pauses_on_its_own() -> None:
    # A hand that leaves the band entirely must not flip the engine's pause
    # flag; only the preview's pause key may do that.
    engine, backend = make_rows_two_hand_engine([1.0] * 5, [None] * 5,
                                                top=0.06, bottom=0.94)
    assert engine.run() == 0
    assert engine.paused is False


def test_the_row_key_is_not_read_back_as_a_preview_control() -> None:
    # The virtual keyboard types into the focused window (usually the preview),
    # so the engine must ignore its own air keys: remapping a row onto a
    # preview control would otherwise trigger that control.
    engine, _ = make_rows_two_hand_engine([0.5] * 2, [None] * 2)
    assert engine._is_air_key("v") is True
    assert engine._is_air_key("b") is True
    assert engine._is_air_key("q") is False
    assert engine._is_air_key("i") is False


def test_pause_is_slash_and_quit_is_backslash() -> None:
    engine, _ = make_rows_two_hand_engine([0.5] * 2, [None] * 2)
    assert PAUSE_KEYS == ("/",)
    assert QUIT_KEYS[0] == "\\"
    # Neither key is on a row, so neither can be typed back by the engine.
    assert engine._is_air_key("/") is False
    assert engine._is_air_key("\\") is False
    # `p` is row 4, so it pauses nothing any more.
    assert "p" not in PAUSE_KEYS
    # `q` is slider cell 19/20 in segatools, so it must not quit any more.
    assert "q" not in QUIT_KEYS


def test_preview_controls_are_free_punctuation() -> None:
    engine, _ = make_rows_two_hand_engine([0.5] * 2, [None] * 2)
    assert (TAB_KEY, CALIBRATE_KEY, SKELETON_KEY) == (".", "'", ";")
    # Every control must be reachable from ``cv2.waitKey``: printable ASCII or
    # Esc. Arrow keys and F-keys never reach the preview.
    for key in CONTROL_KEYS:
        assert key == "esc" or (len(key) == 1 and 32 <= ord(key) < 127), key
    for key in (TAB_KEY, CALIBRATE_KEY, SKELETON_KEY):
        assert engine._is_air_key(key) is False


def test_no_preview_control_is_a_chunithm_binding() -> None:
    # The game and the virtual keyboard share a window, so a control that is
    # also an air row or a slider cell would fire mid-song. segatools binds
    # IR_0..IR_5 and 32 slider cells; every control has to stay off both.
    engine, _ = make_rows_two_hand_engine([0.5] * 2, [None] * 2)
    bound = set(SEGATOOLS_IR_KEYS) | set(SEGATOOLS_SLIDER_KEYS)
    bound |= set(engine.cfg.zones.keys)
    bound |= {engine.cfg.zones.left_key, engine.cfg.zones.right_key}
    for key in CONTROL_KEYS:
        assert key not in bound, f"{key} is a chunithm binding"
    # And the engine's own filter must not swallow any of them either.
    for key in CONTROL_KEYS:
        assert engine._is_air_key(key) is False


def test_calibration_needs_movement() -> None:
    calibration = Calibration(duration=1.0)
    calibration.active = True
    calibration.samples = [0.5] * 20
    assert calibration.finish() is None


def test_calibration_accepts_a_small_sweep() -> None:
    # A hand that only moved a little still produces a usable band; refusing
    # here is what made calibration fail on a hand near the bottom of frame.
    calibration = Calibration(duration=1.0, margin=0.02)
    calibration.active = True
    calibration.samples = [0.70 + 0.005 * i for i in range(10)]
    result = calibration.finish()
    assert result is not None
    top, bottom = result
    assert top < 0.70 and bottom > 0.74


def test_calibration_expands_the_band() -> None:
    calibration = Calibration(duration=1.0, margin=0.02)
    calibration.active = True
    calibration.samples = [0.3 + 0.02 * i for i in range(20)]
    result = calibration.finish()
    assert result is not None
    top, bottom = result
    assert top < 0.3 and bottom > 0.68


def test_calibration_threshold_is_the_midpoint() -> None:
    calibration = Calibration(duration=1.0, margin=0.0)
    calibration.active = True
    calibration.samples = [0.2 + 0.01 * i for i in range(40)]
    assert calibration.threshold() == pytest.approx(0.395)


class FakeTwoHandTracker:
    """Returns a left and a right hand with scripted heights per frame."""

    def __init__(self, camera: FakeCamera, left: list[float | None],
                 right: list[float | None]) -> None:
        self.camera = camera
        self.left = left
        self.right = right
        self.opened = False
        self.closed = False

    def open(self):
        self.opened = True
        return self

    def detect(self, image, timestamp, landmarks=True):
        index = self.camera._index - 1
        hands = []
        for label, heights, x in (("left", self.left, 0.75), ("right", self.right, 0.25)):
            y = heights[index]
            if y is None:
                continue
            hands.append(
                Hand(palm_x=x, palm_y=y, scale=0.2, landmarks=[(x, y)] * 21,
                     label=label, score=0.9)
            )
        return hands

    def reset(self) -> None:
        pass

    def close(self):
        self.closed = True


def make_hands_engine(left: list[float | None], right: list[float | None],
                      **cfg_overrides):
    cfg = Config()
    cfg.output.backend = "dry-run"
    cfg.ui.preview = False
    cfg.zones.mode = "hands"
    cfg.zones.hysteresis = 0.0
    cfg.zones.min_dwell_ms = 0
    cfg.zones.release_delay_ms = 0
    cfg.zones.threshold = 0.5
    for key, value in cfg_overrides.items():
        setattr(cfg.zones, key, value)
    camera = FakeCamera([0.0] * len(left))
    tracker = FakeTwoHandTracker(camera, left, right)
    backend = DryRunKeyboard()
    engine = Engine(cfg, preview=False, backend=backend, camera=camera, tracker=tracker)
    return engine, backend


def test_hands_mode_holds_a_key_per_hand() -> None:
    engine, backend = make_hands_engine([0.2] * 5, [0.8] * 5)
    assert engine.run() == 0
    assert [entry[1] for entry in backend.log if entry[0] == "press"] == [
        keymap.key_code("a")
    ]
    assert backend.held == set()


def test_hands_mode_uses_only_the_highest_hand() -> None:
    engine, backend = make_hands_engine([0.2] * 5, [0.2] * 5)
    assert engine.run() == 0
    presses = [entry[1] for entry in backend.log if entry[0] == "press"]
    assert presses == [keymap.key_code("a")]


def test_hands_mode_keeps_the_raised_hand_after_a_crossing() -> None:
    # The left hand rises above the right one and the landmark model drops it on
    # that frame, leaving a flow-tracked guess. The left key must stay the one
    # that is held instead of switching to the lower, freshly detected hand.
    class CrossingHandsTracker:
        def __init__(self) -> None:
            self.opened = False
            self.closed = False
            self.frames = 0

        def open(self):
            self.opened = True
            return self

        def detect(self, image, timestamp, landmarks=True):
            self.frames += 1
            if self.frames <= 2:
                return [
                    Hand(palm_x=0.25, palm_y=0.80, scale=0.2, landmarks=[],
                         label="left", score=0.9),
                    Hand(palm_x=0.75, palm_y=0.40, scale=0.2, landmarks=[],
                         label="right", score=0.9),
                ]
            return [
                Hand(palm_x=0.25, palm_y=0.10, scale=0.2, landmarks=[],
                     label="left", score=0.9, stale=True, motion=True),
                Hand(palm_x=0.75, palm_y=0.40, scale=0.2, landmarks=[],
                     label="right", score=0.9),
            ]

        def reset(self) -> None:
            pass

        def close(self):
            self.closed = True

    cfg = Config()
    cfg.output.backend = "dry-run"
    cfg.ui.preview = False
    cfg.zones.mode = "hands"
    cfg.zones.hysteresis = 0.0
    cfg.zones.min_dwell_ms = 0
    cfg.zones.release_delay_ms = 0
    cfg.zones.threshold = 0.5
    camera = FakeCamera([0.0] * 6)
    backend = DryRunKeyboard()
    engine = Engine(cfg, preview=False, backend=backend, camera=camera,
                    tracker=CrossingHandsTracker())
    assert engine.run() == 0
    presses = [entry[1] for entry in backend.log if entry[0] == "press"]
    # Only the right hand was above the line at first, then only the left.
    assert presses == [keymap.key_code("b"), keymap.key_code("a")]
    assert backend.held == set()


def test_hands_mode_follows_the_higher_hand() -> None:
    # The right hand starts higher, then the left hand takes over.
    engine, backend = make_hands_engine(
        [0.2] * 5 + [0.1] * 5,
        [0.1] * 5 + [0.2] * 5,
    )
    assert engine.run() == 0
    presses = [entry[1] for entry in backend.log if entry[0] == "press"]
    assert presses == [keymap.key_code("b"), keymap.key_code("a")]


def test_hands_mode_mirror_swaps_the_sides() -> None:
    engine, backend = make_hands_engine([0.2] * 5, [0.8] * 5, mirror=True)
    assert engine.run() == 0
    presses = [entry[1] for entry in backend.log if entry[0] == "press"]
    assert presses == [keymap.key_code("b")]


def test_hands_mode_calibration_writes_the_threshold(tmp_path) -> None:
    engine, _ = make_hands_engine([0.0] * 5, [0.0] * 5)
    engine.cfg.path = tmp_path / "config.toml"
    engine.calibration.samples = [0.2 + 0.01 * i for i in range(40)]
    engine._finish_calibration()
    assert engine.cfg.zones.threshold == pytest.approx(0.395)
    assert engine.gates.left.threshold == pytest.approx(0.395)
    assert (tmp_path / "config.toml").exists()


def test_reload_rebuilds_labels_and_keys(tmp_path) -> None:
    engine, _ = make_hands_engine([0.2] * 5, [0.8] * 5)
    path = tmp_path / "config.toml"
    engine.cfg.path = path
    fresh = Config()
    fresh.zones = fresh.zones.with_keys(["1", "2", "3", "4", "5", "6"])
    fresh.save(path)

    engine._apply_reload(fresh)
    assert engine.labels == ["1", "2", "3", "4", "5", "6"]
    assert engine.key_state is not None
    assert engine.key_state.codes[0] == keymap.key_code("1")


def test_side_tab_drives_the_row_from_movement_only() -> None:
    # The side tab has no hands and no landmarks: a moving region is the input.
    class MovingCamera(FakeCamera):
        def read(self):
            frame = super().read()
            if frame is None:
                return None
            image = frame.image.copy()
            # A blob that walks down the frame, one row per frame.
            y = 4 + (self._index % 5) * 8
            image[y:y + 6, 8:56] = 255
            return Frame(image, frame.index, frame.timestamp,
                         frame.width, frame.height)

    class NoHandsTracker(FakeTracker):
        def detect(self, image, timestamp, landmarks=True):
            raise AssertionError("the side tab must not run hand detection")

    cfg = Config()
    cfg.output.backend = "dry-run"
    cfg.ui.preview = False
    cfg.zones.top = 0.0
    cfg.zones.bottom = 1.0
    cfg.zones.hysteresis = 0.0
    cfg.zones.min_dwell_ms = 0
    cfg.zones.release_delay_ms = 0
    cfg.side.enabled = True
    cfg.side.blur = 0
    cfg.side.dilate = 0
    cfg.side.min_area = 0.001
    camera = MovingCamera([0.0] * 8)
    backend = DryRunKeyboard()
    engine = Engine(cfg, preview=False, backend=backend, camera=camera,
                    tracker=NoHandsTracker(camera))
    assert engine.tab == "side"
    assert engine.run() == 0
    presses = [entry[1] for entry in backend.log if entry[0] == "press"]
    assert presses
    assert all(code in {keymap.key_code(k) for k in cfg.zones.keys}
               for code in presses)
    assert backend.held == set()


def test_side_tab_only_the_highest_blob_drives_a_key() -> None:
    from aircam.side import SideBlob

    engine, backend, _, _ = make_engine([0.0] * 4)
    engine.tab = "side"
    high = SideBlob(x=0.5, y=0.05, width=0.2, height=0.1, area=0.02)
    low = SideBlob(x=0.5, y=0.95, width=0.2, height=0.1, area=0.02)
    zones = engine._side_zones([low, high], 1.0)
    assert zones == {0}
    zones = engine._side_zones([low, high], 1.1)
    assert zones == {0}


def test_side_tab_holds_the_top_tile_while_a_lower_blob_moves() -> None:
    from aircam.side import SideBlob

    engine, _, _, _ = make_engine([0.0] * 4)
    engine.tab = "side"
    held = SideBlob(x=0.5, y=0.05, width=0.2, height=0.1, area=0.02, stale=True)
    moving = SideBlob(x=0.5, y=0.95, width=0.2, height=0.1, area=0.02)
    assert engine._side_zones([moving, held], 1.0) == {0}
    assert engine._side_zones([moving, held], 1.5) == {0}


def test_side_tab_holds_the_key_when_the_blob_stops() -> None:
    from aircam.side import SideBlob

    engine, _, _, _ = make_engine([0.0] * 4)
    engine.tab = "side"
    moving = SideBlob(x=0.5, y=0.5, width=0.2, height=0.1, area=0.02)
    assert engine._side_zones([moving], 1.0) == {3}
    held = SideBlob(x=0.5, y=0.5, width=0.2, height=0.1, area=0.02, stale=True)
    assert engine._side_zones([held], 1.05) == {3}


def test_switching_tabs_releases_every_key() -> None:
    engine, backend, _, _ = make_engine([0.05] * 4)
    engine.key_state = engine._build_key_state()
    engine.tab = "front"
    engine.mapper.update(0.05, 1.0)
    engine.key_state.apply({0})
    assert backend.held
    engine._switch_tab()
    assert engine.tab == "side"
    assert backend.held == set()
    engine._switch_tab()
    assert engine.tab == "front"


def test_the_side_tab_keeps_its_own_mapper() -> None:
    # The side tab has a separate mapper, so its rows never move the front one.
    engine, _, _, _ = make_engine([0.05] * 4)
    assert engine.side_mapper is not engine.mapper
    engine.tab = "side"
    engine._side_zones([], 1.0)
    engine.side_mapper.update(0.85, 1.0)
    assert engine.side_mapper.zone == 5
    assert engine.mapper.zone is None


def test_the_skeleton_notice_fades_after_a_moment(monkeypatch) -> None:
    import aircam.engine as engine_mod

    seen: list[str] = []

    def fake_render(image, mapper, state, labels, *args, **kwargs):
        seen.append(state.notice)
        return image

    monkeypatch.setattr(engine_mod, "render", fake_render)
    engine, _, _, _ = make_engine([0.0] * 4)
    engine.preview_enabled = True
    engine.preview = FakePreview()
    engine.cfg.ui.preview_fps = 0.0
    image = np.zeros((48, 64, 3), np.uint8)

    # ';' toggles the skeleton; the notice lands in the corner on the next
    # frame, because the key is handled after this frame is already drawn.
    engine.preview.key = ";"
    assert engine._handle_preview(image, [], None, set(), 100.0)
    engine.preview.key = None
    assert engine._handle_preview(image, [], None, set(), 100.05)
    assert seen[-1] == "skeleton off"

    # Still there a moment later, gone once the notice window has passed.
    engine._handle_preview(image, [], None, set(), 100.0 + engine_mod.NOTICE_SECONDS / 2)
    assert seen[-1] == "skeleton off"
    engine._handle_preview(image, [], None, set(), 100.0 + engine_mod.NOTICE_SECONDS + 0.1)
    assert seen[-1] == ""


def test_switching_tabs_does_not_write_to_the_bottom_left(monkeypatch) -> None:
    import aircam.engine as engine_mod

    seen: list[str] = []

    def fake_render(image, mapper, state, labels, *args, **kwargs):
        seen.append(state.notice)
        return image

    monkeypatch.setattr(engine_mod, "render", fake_render)
    engine, _, _, _ = make_engine([0.0] * 4)
    engine.preview_enabled = True
    engine.preview = FakePreview()
    engine.cfg.ui.preview_fps = 0.0
    image = np.zeros((48, 64, 3), np.uint8)

    engine.preview.key = "."
    assert engine._handle_preview(image, [], None, set(), 100.0)
    assert engine.tab == "side"
    assert seen[-1] == ""


def test_side_tab_releases_in_the_bottom_dead_zone() -> None:
    from aircam.side import SideBlob

    engine, _, _, _ = make_engine([0.0] * 4)
    engine.tab = "side"
    low = SideBlob(x=0.5, y=0.97, width=0.2, height=0.1, area=0.02)
    assert engine._side_zones([low], 1.0) == set()
    # Just inside the last tile it still presses.
    tile = SideBlob(x=0.5, y=0.85, width=0.2, height=0.1, area=0.02)
    assert engine._side_zones([tile], 1.1) == {5}


def test_side_tab_holds_the_key_while_the_hand_stops() -> None:
    from aircam.side import SideBlob

    engine, _, _, _ = make_engine([0.0] * 4)
    engine.tab = "side"
    moving = SideBlob(x=0.5, y=0.5, width=0.2, height=0.1, area=0.02)
    assert engine._side_zones([moving], 1.0) == {3}
    # No blob at all for a long time: the key is still held, indefinitely.
    assert engine._side_zones([], 30.0) == {3}
    assert engine._side_zones([], 600.0) == {3}


def test_rows_mode_holds_the_key_while_the_hand_stops() -> None:
    # The tracker drops a still hand, so the mapper has to hold the zone or a
    # hand resting at a height would lose its key. The hold is indefinite: only
    # a new position, the dead zone or a reset releases it.
    engine, _, _, _ = make_engine([0.5] * 3)
    assert engine._zones_for([], None, 100.0) == set()
    engine.mapper.update(0.5, 100.0)
    assert engine.mapper.zone == 3
    assert engine._zones_for([], None, 100.5) == {3}
    assert engine._zones_for([], None, 100.0 + 600.0) == {3}
    # A new position in the dead zone releases it.
    assert engine._zones_for([], None, 100.0 + 601.0) == {3}
    engine.mapper.update(0.99, 100.0 + 602.0)
    assert engine.mapper.zone is None


def test_reload_detects_a_saved_config(tmp_path) -> None:
    engine, _ = make_hands_engine([0.2] * 5, [0.8] * 5)
    path = tmp_path / "config.toml"
    engine.cfg.path = path
    fresh = Config()
    fresh.zones = fresh.zones.with_keys(["a", "b", "c", "d", "e", "f"])
    fresh.save(path)
    engine._config_stamp = 0.0

    engine._maybe_reload(10.0)
    assert engine.labels == ["a", "b", "c", "d", "e", "f"]


def test_reload_is_ignored_when_nothing_changed(tmp_path) -> None:
    engine, _ = make_hands_engine([0.2] * 5, [0.8] * 5)
    path = tmp_path / "config.toml"
    engine.cfg.path = path
    engine.cfg.save(path)
    engine._config_stamp = engine._config_mtime()

    engine._maybe_reload(10.0)
    assert engine.labels == ["a", "b"]


def test_sighup_requests_a_reload() -> None:
    engine, _ = make_hands_engine([0.2] * 5, [0.8] * 5)
    engine._on_sighup()
    assert engine._reload_requested is True


def test_sigterm_requests_a_stop() -> None:
    engine, _ = make_hands_engine([0.2] * 5, [0.8] * 5)
    engine._on_sigterm()
    assert engine._stop_requested is True


class FlakyCamera(FakeCamera):
    """Drops the stream once, then reopens with fresh frames."""

    reconnectable = True

    def __init__(self, heights: list[float | None], drop_after: int) -> None:
        super().__init__(heights)
        self.drop_after = drop_after
        self.opens = 0
        self.dropped = False

    def open(self):
        self.opens += 1
        self.opened = True
        return self

    def read(self):
        if not self.dropped and self._index >= self.drop_after:
            self.dropped = True
            return None
        return super().read()


def test_engine_reopens_a_dropped_camera() -> None:
    cfg = Config()
    cfg.output.backend = "dry-run"
    cfg.ui.preview = False
    cfg.zones.top = 0.0
    cfg.zones.bottom = 1.0
    cfg.zones.hysteresis = 0.0
    cfg.zones.min_dwell_ms = 0
    cfg.zones.release_delay_ms = 0
    cfg.camera.reconnect_delay = 0.0
    camera = FlakyCamera([0.05] * 10, drop_after=5)
    tracker = FakeTracker(camera)
    backend = DryRunKeyboard()
    engine = Engine(cfg, preview=False, backend=backend, camera=camera, tracker=tracker)

    assert engine.run() == 0
    assert camera.opens >= 2
    assert backend.held == set()


def test_engine_gives_up_when_the_camera_stays_down() -> None:
    cfg = Config()
    cfg.output.backend = "dry-run"
    cfg.ui.preview = False
    cfg.camera.reconnect_attempts = 2
    cfg.camera.reconnect_delay = 0.0
    camera = FlakyCamera([0.05] * 5, drop_after=5)
    original_open = camera.open

    def open_once():
        if camera.opens >= 1:
            raise CameraError("gone")
        return original_open()

    camera.open = open_once
    tracker = FakeTracker(camera)
    engine = Engine(cfg, preview=False, backend=DryRunKeyboard(),
                    camera=camera, tracker=tracker)
    assert engine.run() == 0
    assert camera.opens == 1
    assert engine._status == "end of stream"

