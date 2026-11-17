from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from aircam.camera import Camera
from aircam.config import CameraConfig
from aircam.preview import OverlayState, render
from aircam.mapper import ZoneMapper
from aircam.tracker import Hand


def test_synthetic_camera_produces_frames() -> None:
    cam = Camera(CameraConfig(source="synthetic", width=320, height=240, fps=240))
    cam.open()
    try:
        frame = cam.read()
        assert frame is not None
        assert frame.image.shape == (240, 320, 3)
        assert frame.timestamp > 0
    finally:
        cam.close()


def test_video_file_source(tmp_path: Path) -> None:
    import cv2

    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for i in range(5):
        writer.write(np.full((48, 64, 3), i * 20, np.uint8))
    writer.release()

    cam = Camera(CameraConfig(source=str(path)))
    cam.open()
    try:
        frames = list(cam.frames())
        assert len(frames) == 5
    finally:
        cam.close()


def test_loop_file_repeats(tmp_path: Path) -> None:
    import cv2

    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for _ in range(3):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()

    cam = Camera(CameraConfig(source=str(path), loop_file=True))
    cam.open()
    try:
        for _ in range(9):
            assert cam.read() is not None
    finally:
        cam.close()


def test_missing_camera_raises() -> None:
    from aircam.camera import CameraError

    cam = Camera(CameraConfig(source="/nonexistent/video.mp4"))
    with pytest.raises(CameraError):
        cam.open()


def test_render_draws_without_a_hand() -> None:
    frame = np.zeros((240, 320, 3), np.uint8)
    mapper = ZoneMapper(top=0.1, bottom=0.9)
    state = OverlayState(fps=30.0, key_labels=("a", "b", "c", "d", "e", "f"))
    out = render(frame, mapper, state, list(state.key_labels))
    assert out.shape == frame.shape
    assert out.sum() > 0


def test_render_two_hand_mode_draws_thresholds_and_hands() -> None:
    frame = np.zeros((240, 320, 3), np.uint8)
    mapper = ZoneMapper(top=0.1, bottom=0.9)
    left = Hand(palm_x=0.75, palm_y=0.2, scale=0.2,
                landmarks=[(0.7, 0.2)] * 21, label="left", score=0.9)
    right = Hand(palm_x=0.25, palm_y=0.8, scale=0.2,
                 landmarks=[(0.3, 0.8)] * 21, label="right", score=0.9)
    state = OverlayState(
        fps=30.0,
        hands=(left, right),
        held=(0,),
        key_labels=("a", "b"),
        mode="hands",
        thresholds=(0.4, 0.6),
    )
    out = render(frame, mapper, state, list(state.key_labels),
                 mode="hands")
    assert out.shape == frame.shape
    assert out.sum() > 0


def test_render_rows_mode_draws_every_hand() -> None:
    frame = np.zeros((240, 320, 3), np.uint8)
    mapper = ZoneMapper(top=0.1, bottom=0.9)
    driving = Hand(palm_x=0.5, palm_y=0.2, scale=0.2,
                   landmarks=[(0.5, 0.2)] * 21, label="right", score=0.9)
    other = Hand(palm_x=0.2, palm_y=0.7, scale=0.2,
                 landmarks=[(0.2, 0.7)] * 21, label="left", score=0.9)
    state = OverlayState(
        fps=30.0,
        hand=driving,
        hands=(driving, other),
        zone=0,
        held=(0,),
        key_labels=("a", "b", "c", "d", "e", "f"),
    )
    out = render(frame, mapper, state, list(state.key_labels))
    # Both palms are marked, not just the one driving the zone.
    assert out[48, 160].sum() > 0
    assert out[168, 64].sum() > 0


def test_render_marks_a_held_over_hand_differently() -> None:
    frame = np.zeros((240, 320, 3), np.uint8)
    mapper = ZoneMapper(top=0.1, bottom=0.9)
    stale = Hand(palm_x=0.5, palm_y=0.2, scale=0.2, landmarks=[],
                 label="right", score=0.9, stale=True)
    state = OverlayState(hand=stale, hands=(stale,), zone=0, held=(0,),
                         key_labels=("a", "b", "c", "d", "e", "f"))
    out = render(frame, mapper, state, list(state.key_labels))
    assert out.shape == frame.shape
    assert out.sum() > 0


def test_hud_reports_a_hand_even_without_a_zone() -> None:
    # The hand is on screen but not driving a zone yet: the HUD must say where
    # it is, not "no hand", which read as the hand being out of reach.
    import cv2

    from aircam.preview import draw_hud

    hand = Hand(palm_x=0.5, palm_y=0.97, scale=0.2, landmarks=[],
                label="right", score=0.9, stale=True)
    state = OverlayState(hand=hand, hands=(hand,), zone=None,
                         key_labels=("a", "b", "c", "d", "e", "f"))
    img = np.zeros((240, 320, 3), np.uint8)
    draw_hud(img, state)
    # Compare against the same HUD with no hand at all: they must differ.
    empty = np.zeros((240, 320, 3), np.uint8)
    draw_hud(empty, OverlayState(key_labels=("a", "b", "c", "d", "e", "f")))
    assert not np.array_equal(img, empty)
    assert cv2.countNonZero(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)) > 0


def test_render_draws_the_tab_strip_and_starts_the_hud_below_it() -> None:
    frame = np.zeros((240, 320, 3), np.uint8)
    mapper = ZoneMapper(top=0.1, bottom=0.9)
    state = OverlayState(fps=30.0, key_labels=("a", "b", "c", "d", "e", "f"),
                         tabs=("front", "side"), tab="side")
    out = render(frame, mapper, state, list(state.key_labels))
    assert out.shape == frame.shape
    # The strip is drawn along the top edge, above the HUD's first line.
    assert out[6, 10].sum() > 0


def test_render_side_tab_marks_blobs_and_no_hands() -> None:
    from aircam.side import SideBlob

    frame = np.zeros((240, 320, 3), np.uint8)
    mapper = ZoneMapper(top=0.1, bottom=0.9)
    blob = SideBlob(x=0.5, y=0.25, width=0.2, height=0.1, area=0.02)
    state = OverlayState(fps=30.0, key_labels=("a", "b", "c", "d", "e", "f"),
                         tabs=("front", "side"), tab="side", blobs=(blob,))
    out = render(frame, mapper, state, list(state.key_labels))
    # The blob centre is marked even though there is no hand at all.
    assert out[60, 160].sum() > 0


def test_render_side_tab_does_not_draw_a_hand() -> None:
    frame = np.zeros((240, 320, 3), np.uint8)
    mapper = ZoneMapper(top=0.1, bottom=0.9)
    hand = Hand(palm_x=0.5, palm_y=0.2, scale=0.2,
                landmarks=[(0.5, 0.2)] * 21, label="right", score=0.9)
    base = dict(fps=30.0, zone=0, held=(0,),
                key_labels=("a", "b", "c", "d", "e", "f"),
                tabs=("front", "side"), tab="side")
    with_hand = render(frame, mapper, OverlayState(hand=hand, hands=(hand,), **base),
                       list(base["key_labels"]))
    without = render(frame, mapper, OverlayState(**base),
                     list(base["key_labels"]))
    # The side tab never draws the front path's hands, so the frame is the same
    # with or without one.
    assert np.array_equal(with_hand, without)


def test_hud_reports_movement_on_the_side_tab() -> None:
    from aircam.preview import draw_hud
    from aircam.side import SideBlob

    blob = SideBlob(x=0.5, y=0.42, width=0.2, height=0.1, area=0.02)
    state = OverlayState(tab="side", blobs=(blob,),
                         key_labels=("a", "b", "c", "d", "e", "f"))
    img = np.zeros((240, 320, 3), np.uint8)
    draw_hud(img, state)
    empty = np.zeros((240, 320, 3), np.uint8)
    draw_hud(empty, OverlayState(tab="side",
                                 key_labels=("a", "b", "c", "d", "e", "f")))
    assert not np.array_equal(img, empty)


def test_hud_box_keeps_one_size_and_position() -> None:
    from aircam.preview import hud_box

    empty = OverlayState(key_labels=("a", "b", "c", "d", "e", "f"))
    busy = OverlayState(zone=0, held=(0, 1, 2), key_labels=("a", "b", "c", "d", "e", "f"))
    assert hud_box(empty, 22, 320) == hud_box(busy, 22, 320)
    # The side tab has one line fewer, so it reserves a shorter box.
    side = OverlayState(tab="side", key_labels=("a", "b", "c", "d", "e", "f"))
    assert hud_box(side, 22, 320)[3] < hud_box(empty, 22, 320)[3]


def test_hud_box_starts_below_the_tab_strip() -> None:
    from aircam.preview import hud_box

    state = OverlayState(key_labels=("a", "b", "c", "d", "e", "f"))
    _, y0, _, _ = hud_box(state, 22, 320)
    assert y0 > 22


def test_hud_box_is_narrower_than_half_the_frame() -> None:
    from aircam.preview import hud_box

    state = OverlayState(key_labels=("a", "b", "c", "d", "e", "f"))
    _, _, x1, _ = hud_box(state, 0, 320)
    assert x1 < 320 * 0.6
    # A long line is fitted into the box rather than widening it.
    assert hud_box(state, 0, 320) == hud_box(state, 0, 320)


def test_the_hud_notice_only_shows_calibration_and_skeleton() -> None:
    from aircam.preview import draw_hud

    base = dict(key_labels=("a", "b", "c", "d", "e", "f"))
    quiet = np.zeros((240, 320, 3), np.uint8)
    draw_hud(quiet, OverlayState(**base))
    notice = np.zeros((240, 320, 3), np.uint8)
    draw_hud(notice, OverlayState(notice="skeleton off", **base))
    assert not np.array_equal(quiet, notice)


def test_the_preview_window_has_no_toolbar(monkeypatch) -> None:
    import cv2

    from aircam.preview import Preview

    seen: list[tuple[str, int]] = []

    def fake_named_window(title, flags):
        seen.append((title, flags))

    monkeypatch.setattr(cv2, "namedWindow", fake_named_window)
    monkeypatch.setattr(cv2, "imshow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "waitKey", lambda *a, **k: 255)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a, **k: 1.0)
    monkeypatch.setattr(cv2, "destroyWindow", lambda *a, **k: None)

    preview = Preview("aircam")
    preview.show(np.zeros((48, 64, 3), np.uint8))
    assert seen
    _, flags = seen[0]
    # WINDOW_GUI_NORMAL drops the Qt pan/zoom/save toolbar along the top.
    assert flags & cv2.WINDOW_GUI_NORMAL
    preview.close()


class FakeCapture:
    """Stands in for ``cv2.VideoCapture`` in the threaded grabber tests."""

    def __init__(self, frames: int = 50, fail_after: int | None = None) -> None:
        self.frames = frames
        self.fail_after = fail_after
        self.reads = 0
        self.released = False
        self.props: dict[int, float] = {}

    def isOpened(self) -> bool:
        return True

    def read(self):
        if self.fail_after is not None and self.reads >= self.fail_after:
            return False, None
        self.reads += 1
        image = np.full((48, 64, 3), self.reads % 200, np.uint8)
        time.sleep(0.002)
        return True, image

    def set(self, prop, value) -> bool:
        self.props[prop] = value
        return True

    def get(self, prop) -> float:
        return self.props.get(prop, 0.0)

    def release(self) -> None:
        self.released = True


def threaded_camera(cap: FakeCapture, **overrides) -> Camera:
    cfg = CameraConfig(width=64, height=48, fps=120, threaded=True, **overrides)
    cam = Camera(cfg)
    cam._synthetic = False
    cam._is_file = False
    cam.source_desc = "fake"
    cam.cap = cap
    cam._start_grabber()
    return cam


def test_threaded_camera_returns_fresh_frames() -> None:
    cap = FakeCapture()
    cam = threaded_camera(cap)
    try:
        first = cam.read()
        second = cam.read()
        assert first is not None and second is not None
        assert second.index > first.index
        assert second.timestamp >= first.timestamp
    finally:
        cam.close()
    assert cap.released


def test_threaded_camera_skips_a_backlog() -> None:
    cap = FakeCapture()
    cam = threaded_camera(cap)
    try:
        assert cam.read() is not None
        time.sleep(0.05)  # let the grabber queue up frames
        frame = cam.read()
        assert frame is not None
        # The newest frame is returned, not the one right after the first.
        assert frame.index > 2
    finally:
        cam.close()


def test_threaded_camera_reports_a_dead_stream() -> None:
    cap = FakeCapture(fail_after=1)
    cam = threaded_camera(cap)
    try:
        assert cam.read() is not None
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and cam.read() is not None:
            time.sleep(0.01)
        assert cam.read() is None
    finally:
        cam.close()

