"""Configuration for aircam, stored as TOML under ``~/.config/aircam``."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

from . import keymap

APP_NAME = "aircam"

# Brokenithm's six air rows, top to bottom. The PC-side chuniio adapter expects
# these keys for air zones 4, 5, 2, 3, 0, 1 in that order. They match the
# segatools defaults, where IR_0..IR_5 are Z X C V B N (IR_6 = M is unused).
DEFAULT_AIR_KEYS = ["b", "n", "c", "v", "z", "x"]

DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
DEFAULT_MODEL_SHA256 = (
    "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
)


def config_home() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / APP_NAME


def cache_home() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / APP_NAME


def default_config_path() -> Path:
    override = os.environ.get("AIRCAM_CONFIG")
    return Path(override) if override else config_home() / "config.toml"


def default_model_path() -> Path:
    override = os.environ.get("AIRCAM_MODEL")
    return Path(override) if override else cache_home() / "hand_landmarker.task"


@dataclass
class CameraConfig:
    index: int = 0
    source: str = ""
    # Only the hand height matters, so a small frame is enough. It is also the
    # single biggest framerate win on cheap webcams: this one delivers ~25 fps
    # at 320x240 but only ~12 fps at 640x480 and above.
    width: int = 320
    height: int = 240
    fps: int = 60
    fourcc: str = "MJPG"
    buffer_size: int = 1
    threaded: bool = True
    flip_vertical: bool = False
    loop_file: bool = False
    reconnect_attempts: int = 5
    reconnect_delay: float = 1.0

    def __post_init__(self) -> None:
        self.index = max(0, int(self.index))
        self.width = max(160, int(self.width))
        self.height = max(120, int(self.height))
        self.fps = min(240, max(1, int(self.fps)))
        self.fourcc = str(self.fourcc or "").strip()[:4]
        self.buffer_size = min(16, max(1, int(self.buffer_size)))
        self.reconnect_attempts = max(0, int(self.reconnect_attempts))
        self.reconnect_delay = min(30.0, max(0.0, float(self.reconnect_delay)))


@dataclass
class TrackingConfig:
    model: str = ""
    num_hands: int = 2
    hand: str = "any"
    min_detection_confidence: float = 0.4
    min_presence_confidence: float = 0.4
    min_tracking_confidence: float = 0.4
    # Only the hand height drives input, so smoothing is kept low: it is pure
    # added latency between the hand moving and the key changing.
    smoothing: float = 0.15
    min_hand_scale: float = 0.0
    # A hand moving faster than this (normalised distance per frame) is tracked
    # almost raw, so a fast sweep does not trail the hand by several frames.
    fast_motion: float = 0.05
    # A fast hand is often blurred and missed for a frame or two. Hold the last
    # known position for this many frames instead of dropping the hand, so the
    # key stays at roughly the right place until the hand is seen again.
    hold_frames: int = 3
    # A hand that was not moving is safe to hold much longer: freezing it cannot
    # be wrong, and a hand resting low or at the edge of the frame is exactly
    # the one the detector keeps losing. Long enough to ride out an idle hand
    # blinking in and out, short enough that pulling the hand away still
    # releases the key.
    still_hold_frames: int = 12
    max_width: int = 320
    delegate: str = "cpu"
    # Camera mounted on its side: rotate every frame before detection so the
    # hand reaches the model upright.
    rotate: int = 0
    # A hand seen edge-on (camera beside the player) is often missed entirely.
    # Retry with the frame turned 90/270 only when the normal pass finds nothing,
    # so the fast path keeps its latency.
    sideways: bool = True
    # A hand held close to the camera fills the frame and the palm detector
    # needs margin around it, so a miss is retried with a border added. The
    # border is a fraction of the frame size on each side.
    pad: float = 0.18
    # How long the last known position is kept for the preview after the input
    # path has given up on a hand, so the hand is always drawn somewhere.
    ghost_frames: int = 40
    # Fraction of the 21 landmarks that must be confidently present for a
    # detection to count as a real hand. A chair edge or a sleeve can produce a
    # handful of points and be reported as a hand; a real hand has most of its
    # joints. Below this the hand is kept and drawn, but flagged weak so it
    # loses to a solid detection.
    min_joints: float = 0.5
    # Local optical flow is more trustworthy than a blind prediction when the
    # landmark model drops a moving hand. It only ever runs on a patch seeded by
    # a real detection, so it cannot acquire an arbitrary moving object.
    motion: bool = True

    def __post_init__(self) -> None:
        self.num_hands = min(4, max(1, int(self.num_hands)))
        self.hand = self.hand.lower()
        if self.hand not in {"any", "left", "right"}:
            raise ValueError("tracking.hand must be any, left or right")
        self.delegate = self.delegate.lower()
        if self.delegate not in {"cpu", "gpu"}:
            raise ValueError("tracking.delegate must be cpu or gpu")
        self.rotate = int(self.rotate) % 360
        if self.rotate not in {0, 90, 180, 270}:
            raise ValueError("tracking.rotate must be 0, 90, 180 or 270")
        # 0 disables downscaling; otherwise clamp to something MediaPipe likes.
        self.max_width = 0 if int(self.max_width) <= 0 else min(1920, max(160, int(self.max_width)))
        self.hold_frames = min(30, max(0, int(self.hold_frames)))
        self.still_hold_frames = min(120, max(0, int(self.still_hold_frames)))
        self.ghost_frames = min(600, max(0, int(self.ghost_frames)))
        self.fast_motion = min(1.0, max(0.0, float(self.fast_motion)))
        self.pad = min(1.0, max(0.0, float(self.pad)))
        self.min_joints = min(1.0, max(0.0, float(self.min_joints)))
        self.motion = bool(self.motion)
        for name in (
            "min_detection_confidence",
            "min_presence_confidence",
            "min_tracking_confidence",
            "smoothing",
            "min_hand_scale",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"tracking.{name} must be between 0 and 1")
            setattr(self, name, value)


@dataclass
class ZoneConfig:
    count: int = 6
    top: float = 0.06
    bottom: float = 0.94
    # Strip at the bottom of the band with no tiles at all. A hand there holds
    # nothing instead of being pinned to the last row, so lowering the hand out
    # of the play area releases the key.
    dead_zone: float = 0.06
    keys: list[str] = field(default_factory=lambda: list(DEFAULT_AIR_KEYS))
    simple: bool = False
    simple_key: str = "space"
    hysteresis: float = 0.0
    release_delay_ms: int = 0
    min_dwell_ms: int = 0
    # How long a hand that stops in the air keeps its key. Resting at a height
    # is a normal way to hold a note, and the landmark model drops a still hand,
    # so stillness must never release the key on its own. ``0`` holds
    # indefinitely; a positive value releases after that many milliseconds.
    hold_ms: int = 0
    mode: str = "rows"
    left_key: str = "a"
    right_key: str = "b"
    threshold: float = 0.5
    mirror: bool = False

    def __post_init__(self) -> None:
        self.mode = self.mode.lower()
        if self.mode not in {"rows", "hands"}:
            raise ValueError("zones.mode must be rows or hands")
        self.count = min(16, max(1, int(self.count)))
        self.top = min(0.95, max(0.0, float(self.top)))
        self.bottom = min(1.0, max(0.05, float(self.bottom)))
        if self.bottom - self.top < 0.1:
            raise ValueError("zones.bottom must be at least 0.1 below zones.top")
        # The dead zone cannot swallow the tiles: leave at least 5% for them.
        self.dead_zone = min(
            max(0.0, float(self.dead_zone)),
            max(0.0, self.bottom - self.top - 0.05),
        )
        self.hysteresis = min(0.2, max(0.0, float(self.hysteresis)))
        self.release_delay_ms = max(0, int(self.release_delay_ms))
        self.min_dwell_ms = max(0, int(self.min_dwell_ms))
        self.hold_ms = min(10000, max(0, int(self.hold_ms)))
        self.threshold = min(0.95, max(0.05, float(self.threshold)))
        self.keys = [str(k) for k in self.keys]
        if len(self.keys) != self.count:
            raise ValueError(
                f"zones.keys has {len(self.keys)} entries but zones.count is {self.count}"
            )
        keymap.resolve_all(self.keys)
        keymap.key_code(self.simple_key)
        keymap.key_code(self.left_key)
        keymap.key_code(self.right_key)

    @property
    def release_delay(self) -> float:
        return self.release_delay_ms / 1000.0

    @property
    def min_dwell(self) -> float:
        return self.min_dwell_ms / 1000.0

    @property
    def hold(self) -> float:
        return self.hold_ms / 1000.0

    def with_keys(self, keys: list[str]) -> "ZoneConfig":
        return replace(self, keys=keys, count=len(keys))


@dataclass
class SideConfig:
    """Side-tracking tab: movement instead of hand landmarks.

    The camera beside the player sees the hand edge-on, where the landmark model
    is weakest. This path differences consecutive frames instead, so anything
    that moves counts as input. It is completely separate from the front
    detection: its own frame history, blobs and mapper.
    """

    # Start on the side tab instead of the front one.
    enabled: bool = False
    # Per-pixel difference that counts as movement, in grey levels.
    threshold: int = 20
    # Smallest blob worth reporting, as a fraction of the frame area.
    min_area: float = 0.002
    # Odd blur kernel applied before differencing; 0 or 1 disables it.
    blur: int = 5
    # Dilation passes, so a thin moving edge becomes one blob.
    dilate: int = 2
    # Frames a blob that stopped moving keeps its last height held, which is
    # what keeps the key down while the hand rests at a height.
    hold_frames: int = 6

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        self.threshold = min(255, max(1, int(self.threshold)))
        self.min_area = min(1.0, max(0.0, float(self.min_area)))
        self.blur = max(0, int(self.blur))
        if self.blur and self.blur % 2 == 0:
            self.blur += 1
        self.dilate = min(16, max(0, int(self.dilate)))
        self.hold_frames = min(120, max(0, int(self.hold_frames)))


@dataclass
class OutputConfig:
    backend: str = "uinput"
    device_name: str = "aircam virtual keyboard"
    vendor: int = 0x1209
    product: int = 0xA1C0
    phys: str = "usb-aircam/input0"

    def __post_init__(self) -> None:
        self.backend = self.backend.lower()
        if self.backend not in {"uinput", "ydotool", "dry-run"}:
            raise ValueError("output.backend must be uinput, ydotool or dry-run")
        self.vendor = int(self.vendor) & 0xFFFF
        self.product = int(self.product) & 0xFFFF
        self.device_name = self.device_name[:79] or "aircam virtual keyboard"
        self.phys = str(self.phys or "")[:79]


@dataclass
class UiConfig:
    preview: bool = True
    show_skeleton: bool = True
    window: str = "aircam"
    scale: float = 1.0
    preview_fps: float = 30.0
    stats: bool = False

    def __post_init__(self) -> None:
        self.scale = min(2.0, max(0.25, float(self.scale)))
        self.preview_fps = min(240.0, max(0.0, float(self.preview_fps)))


@dataclass
class Config:
    camera: CameraConfig = field(default_factory=CameraConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    zones: ZoneConfig = field(default_factory=ZoneConfig)
    side: SideConfig = field(default_factory=SideConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    ui: UiConfig = field(default_factory=UiConfig)
    path: Path | None = None

    @property
    def model_path(self) -> Path:
        if self.tracking.model:
            return Path(self.tracking.model).expanduser()
        return default_model_path()

    def save(self, path: Path | None = None) -> Path:
        target = Path(path) if path else (self.path or default_config_path())
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(to_toml(self), encoding="utf-8")
        self.path = target
        return target


def _fmt(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_fmt(v) for v in value) + "]"
    text = str(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{text}"'


def to_toml(cfg: Config) -> str:
    lines: list[str] = ["# aircam configuration", ""]
    sections = {
        "camera": cfg.camera,
        "tracking": cfg.tracking,
        "zones": cfg.zones,
        "side": cfg.side,
        "output": cfg.output,
        "ui": cfg.ui,
    }
    for name, section in sections.items():
        lines.append(f"[{name}]")
        for key, value in vars(section).items():
            lines.append(f"{key} = {_fmt(value)}")
        lines.append("")
    return "\n".join(lines)


def from_dict(data: dict, path: Path | None = None) -> Config:
    def section(name: str, cls):
        raw = data.get(name) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"[{name}] must be a table")
        known = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    return Config(
        camera=section("camera", CameraConfig),
        tracking=section("tracking", TrackingConfig),
        zones=section("zones", ZoneConfig),
        side=section("side", SideConfig),
        output=section("output", OutputConfig),
        ui=section("ui", UiConfig),
        path=path,
    )


def load(path: Path | None = None) -> Config:
    """Load the config, falling back to defaults when the file is missing."""

    target = Path(path) if path else default_config_path()
    if not target.exists():
        return Config(path=target)
    with target.open("rb") as fh:
        data = tomllib.load(fh)
    return from_dict(data, path=target)
