from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from aircam import config as config_mod
from aircam.hands import build_gates
from aircam.mapper import ZoneMapper


def test_defaults_are_valid() -> None:
    cfg = config_mod.Config()
    assert cfg.zones.count == 6
    assert len(cfg.zones.keys) == 6
    assert cfg.output.backend == "uinput"


def test_round_trip_through_toml(tmp_path: Path) -> None:
    cfg = config_mod.Config()
    cfg.zones.top = 0.12
    cfg.zones.bottom = 0.88
    cfg.zones.keys = ["a", "s", "d", "f", "g", "h"]
    cfg.tracking.smoothing = 0.2
    cfg.camera.index = 2
    path = cfg.save(tmp_path / "config.toml")

    reloaded = config_mod.load(path)
    assert reloaded.zones.top == pytest.approx(0.12)
    assert reloaded.zones.bottom == pytest.approx(0.88)
    assert reloaded.zones.keys == ["a", "s", "d", "f", "g", "h"]
    assert reloaded.tracking.smoothing == pytest.approx(0.2)
    assert reloaded.camera.index == 2


def test_saved_file_is_parseable_toml(tmp_path: Path) -> None:
    path = config_mod.Config().save(tmp_path / "config.toml")
    data = tomllib.loads(path.read_text())
    assert set(data) == {"camera", "tracking", "zones", "side", "output", "ui"}
    assert data["zones"]["count"] == 6


def test_unknown_keys_are_ignored(tmp_path: Path) -> None:
    path = tmp_path / "config.toml"
    path.write_text("[zones]\ncount = 6\ntop = 0.1\nfuture_option = 3\n")
    cfg = config_mod.load(path)
    assert cfg.zones.top == pytest.approx(0.1)


def test_key_count_must_match_zone_count() -> None:
    with pytest.raises(ValueError):
        config_mod.ZoneConfig(count=6, keys=["a", "b"])


def test_bad_key_name_is_rejected() -> None:
    with pytest.raises(KeyError):
        config_mod.ZoneConfig(count=2, keys=["a", "notakey"])


def test_band_must_have_height() -> None:
    with pytest.raises(ValueError):
        config_mod.ZoneConfig(top=0.5, bottom=0.55)


def test_backend_choices() -> None:
    with pytest.raises(ValueError):
        config_mod.OutputConfig(backend="magic")


def test_hand_choice() -> None:
    with pytest.raises(ValueError):
        config_mod.TrackingConfig(hand="both")


def test_missing_file_gives_defaults(tmp_path: Path) -> None:
    cfg = config_mod.load(tmp_path / "absent.toml")
    assert cfg.zones.count == 6
    assert cfg.path == tmp_path / "absent.toml"


def test_hands_mode_defaults() -> None:
    cfg = config_mod.Config()
    assert cfg.zones.mode == "rows"
    cfg.zones.mode = "hands"
    cfg.zones.__post_init__()
    assert cfg.zones.left_key == "a"
    assert cfg.zones.right_key == "b"
    assert cfg.zones.threshold == pytest.approx(0.5)


def test_bad_zone_mode_is_rejected() -> None:
    with pytest.raises(ValueError):
        config_mod.ZoneConfig(mode="fingers")


def test_bad_hand_key_is_rejected() -> None:
    with pytest.raises(KeyError):
        config_mod.ZoneConfig(left_key="notakey")


def test_hands_settings_round_trip(tmp_path: Path) -> None:
    cfg = config_mod.Config()
    cfg.zones.mode = "hands"
    cfg.zones.left_key = "space"
    cfg.zones.right_key = "enter"
    cfg.zones.threshold = 0.42
    cfg.zones.mirror = True
    cfg.camera.reconnect_attempts = 3
    path = cfg.save(tmp_path / "config.toml")

    reloaded = config_mod.load(path)
    assert reloaded.zones.mode == "hands"
    assert reloaded.zones.left_key == "space"
    assert reloaded.zones.right_key == "enter"
    assert reloaded.zones.threshold == pytest.approx(0.42)
    assert reloaded.zones.mirror is True
    assert reloaded.camera.reconnect_attempts == 3


def test_latency_defaults() -> None:
    cfg = config_mod.Config()
    assert cfg.camera.fps == 60
    assert cfg.camera.width == 320
    assert cfg.camera.height == 240
    assert cfg.camera.threaded is True
    assert cfg.camera.buffer_size == 1
    assert cfg.camera.fourcc == "MJPG"
    assert cfg.tracking.num_hands == 2
    assert cfg.tracking.max_width == 320
    assert cfg.tracking.delegate == "cpu"
    assert cfg.ui.preview_fps == pytest.approx(30.0)


def test_latency_first_input_defaults() -> None:
    """The input path must not add debounce latency out of the box."""

    cfg = config_mod.Config()
    assert cfg.zones.hysteresis == 0.0
    assert cfg.zones.release_delay_ms == 0
    assert cfg.zones.min_dwell_ms == 0
    assert cfg.zones.dead_zone == pytest.approx(0.06)
    assert cfg.zones.hold_ms == 1500
    assert cfg.tracking.smoothing == pytest.approx(0.15)
    assert cfg.tracking.fast_motion == pytest.approx(0.05)
    assert cfg.tracking.hold_frames == 3
    assert cfg.tracking.still_hold_frames == 12
    assert cfg.tracking.min_joints == pytest.approx(0.5)
    assert cfg.tracking.motion is True

    mapper = ZoneMapper()
    assert mapper.hysteresis == 0.0
    assert mapper.release_delay == 0.0
    assert mapper.min_dwell == 0.0
    assert mapper.dead_zone == pytest.approx(0.06)
    assert mapper.hold == pytest.approx(1.5)
    assert mapper.clamp is True

    gates = build_gates(cfg.zones)
    assert gates.left.hysteresis == 0.0
    assert gates.left.release_delay == 0.0


def test_mapper_presses_on_the_frame_the_line_is_crossed() -> None:
    mapper = ZoneMapper()
    assert mapper.update(0.10, 0.0) == {0}
    # One frame later the hand is in zone 3: the key changes immediately.
    assert mapper.update(0.50, 1 / 25) == {3}
    assert mapper.update(0.85, 2 / 25) == {5}


def test_gate_presses_and_releases_on_the_crossing_frame() -> None:
    gates = build_gates(config_mod.Config().zones)
    assert gates.update(0.60, 0.70, 0.0) == set()
    assert gates.update(0.40, None, 1 / 25) == {0}
    assert gates.update(0.60, None, 2 / 25) == set()


def test_latency_settings_round_trip(tmp_path: Path) -> None:
    cfg = config_mod.Config()
    cfg.camera.fps = 120
    cfg.camera.fourcc = "YUYV"
    cfg.camera.threaded = False
    cfg.camera.buffer_size = 4
    cfg.tracking.max_width = 0
    cfg.tracking.delegate = "gpu"
    cfg.tracking.smoothing = 0.1
    cfg.tracking.fast_motion = 0.2
    cfg.tracking.hold_frames = 8
    cfg.ui.preview_fps = 0.0
    cfg.ui.stats = True
    cfg.output.phys = "usb-test/input0"
    path = cfg.save(tmp_path / "config.toml")

    reloaded = config_mod.load(path)
    assert reloaded.camera.fps == 120
    assert reloaded.camera.fourcc == "YUYV"
    assert reloaded.camera.threaded is False
    assert reloaded.camera.buffer_size == 4
    assert reloaded.tracking.max_width == 0
    assert reloaded.tracking.delegate == "gpu"
    assert reloaded.tracking.fast_motion == pytest.approx(0.2)
    assert reloaded.tracking.hold_frames == 8
    assert reloaded.ui.preview_fps == 0.0
    assert reloaded.ui.stats is True
    assert reloaded.output.phys == "usb-test/input0"


def test_bad_delegate_is_rejected() -> None:
    with pytest.raises(ValueError):
        config_mod.TrackingConfig(delegate="tpu")


def test_camera_values_are_clamped() -> None:
    cam = config_mod.CameraConfig(fps=1000, buffer_size=0, fourcc="MJPGEXTRA")
    assert cam.fps == 240
    assert cam.buffer_size == 1
    assert cam.fourcc == "MJPG"
