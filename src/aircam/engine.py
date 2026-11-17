"""The main loop: camera -> tracker -> zones -> keyboard."""

from __future__ import annotations

import signal
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from . import config as config_mod, keymap, output as output_mod
from .camera import Camera, CameraError
from .config import Config
from .hands import HandGates, build_gates, split_hands
from .mapper import ZoneMapper
from .preview import OverlayState, Preview, render
from .side import SideTracker, pick_blob
from .tracker import HandTracker, ModelError, pick_hand

PAUSE_KEY = "/"
# Preview controls must stay off every key chunithm itself binds, because the
# virtual keyboard types into the focused window (usually the preview) and the
# game's own input path can type the same keys back. segatools' backflow config
# binds IR_0..IR_5 to ``z x c v b n`` and the 32 slider cells to
# ``a s d f g h j k l q w e r t y u`` (two cells per key), so every letter is
# spoken for. The controls therefore live in the free punctuation keys.
SEGATOOLS_IR_KEYS = ("z", "x", "c", "v", "b", "n")
SEGATOOLS_SLIDER_KEYS = (
    "a", "s", "d", "f", "g", "h", "j", "k", "l", "q",
    "w", "e", "r", "t", "y", "u",
)
PAUSE_KEYS = ("/",)
QUIT_KEY = "\\"
# ``q`` is slider cell 19/20, so it quit aircam mid-song and had to go.
QUIT_KEYS = ("\\", "esc")
# The preview only ever sees ASCII 32..126 plus Esc (``cv2.waitKey(1) & 0xFF``),
# so the controls live in the punctuation rows: ``.`` ``'`` ``;`` are free in
# segatools and backflow, and none of them is an air row or a slider cell.
CALIBRATE_KEY = "'"
SKELETON_KEY = ";"
MIRROR_KEY = "m"
TAB_KEY = "."

# Every character the preview reacts to. Kept together so a test can prove none
# of them is a chunithm binding.
CONTROL_KEYS = (
    *PAUSE_KEYS,
    *QUIT_KEYS,
    CALIBRATE_KEY,
    SKELETON_KEY,
    MIRROR_KEY,
    TAB_KEY,
)

# Seconds the bottom-left notice stays on screen before it fades out.
NOTICE_SECONDS = 2.5

TABS = ("front", "side")

RELOAD_INTERVAL = 1.0


@dataclass
class Calibration:
    """Collects hand heights and turns them into a zone band or a threshold."""

    duration: float = 5.0
    margin: float = 0.03
    samples: list[float] = field(default_factory=list)
    started: float = 0.0
    active: bool = False

    def start(self, now: float | None = None) -> None:
        self.samples.clear()
        self.started = time.monotonic() if now is None else now
        self.active = True

    def add(self, y: float) -> None:
        if self.active:
            self.samples.append(y)

    @property
    def remaining(self) -> float:
        return max(0.0, self.duration - (time.monotonic() - self.started))

    def finish(self) -> tuple[float, float] | None:
        self.active = False
        if len(self.samples) < 6:
            return None
        low = min(self.samples)
        high = max(self.samples)
        # A hand that only moved a little is still usable: a narrow band just
        # means the rows are packed tighter, which beats refusing to calibrate.
        if high - low < 0.04:
            return None
        top = max(0.0, low - self.margin)
        bottom = min(1.0, high + self.margin)
        return top, bottom

    def threshold(self) -> float | None:
        """Midpoint of the swept range, for two-hand mode."""

        result = self.finish()
        if result is None:
            return None
        top, bottom = result
        return (top + bottom) / 2.0


class Engine:
    def __init__(self, cfg: Config, *, preview: bool | None = None,
                 backend=None, camera: Camera | None = None,
                 tracker: HandTracker | None = None) -> None:
        self.cfg = cfg
        self.preview_enabled = cfg.ui.preview if preview is None else preview
        self.camera = camera or Camera(cfg.camera)
        self.tracker = tracker or HandTracker(cfg.tracking, cfg.model_path)
        self.backend = backend
        self.mapper = self._build_mapper()
        self.gates = self._build_gates()
        self.labels = self._build_labels()
        self.key_state: output_mod.KeyState | None = None
        self.side = SideTracker(cfg.side)
        self.side_mapper = self._build_mapper()
        self.tab = "side" if cfg.side.enabled else "front"
        self.preview = Preview(cfg.ui.window, cfg.ui.scale)
        self.paused = False
        self.calibration = Calibration()
        self._fps: deque[float] = deque(maxlen=30)
        self._latency: deque[float] = deque(maxlen=60)
        self._inference_ms = 0.0
        self._status = ""
        # Bottom-left preview line. Only calibration and skeleton notices land
        # here, and they fade after NOTICE_SECONDS so the corner stays clear.
        self._notice = ""
        self._notice_until = 0.0
        self._error = ""
        self._reload_requested = False
        self._reload_check = 0.0
        self._config_stamp = self._config_mtime()
        self._stop_requested = False
        self._empty_reconnects = 0
        self._preview_open = False
        self._preview_deadline = 0.0
        self._stats_deadline = 0.0
        self._previous_sighup = None
        self._previous_sigterm = None
        self._air_codes = self._collect_air_codes()

    def _collect_air_codes(self) -> set[int]:
        """evdev codes that aircam itself emits as air input.

        These must never be read back as preview controls. A row key that is
        also a preview control gets typed back into the focused preview window
        by the virtual keyboard, so the engine ignores its own air keys even
        though the shipped pause key (``\\``) is on no row.
        """

        zones = self.cfg.zones
        names = list(zones.keys)
        if zones.simple:
            names.append(zones.simple_key)
        if zones.mode == "hands":
            names += [zones.left_key, zones.right_key]
        codes: set[int] = set()
        for name in names:
            try:
                codes.add(keymap.key_code(name))
            except KeyError:
                continue
        return codes

    # -- construction -----------------------------------------------------

    @property
    def mode(self) -> str:
        return self.cfg.zones.mode

    def _build_mapper(self) -> ZoneMapper:
        cfg = self.cfg
        return ZoneMapper(
            count=cfg.zones.count,
            top=cfg.zones.top,
            bottom=cfg.zones.bottom,
            dead_zone=cfg.zones.dead_zone,
            hysteresis=cfg.zones.hysteresis,
            release_delay=cfg.zones.release_delay,
            min_dwell=cfg.zones.min_dwell,
            hold=cfg.zones.hold,
            simple=cfg.zones.simple,
        )

    def _build_gates(self) -> HandGates:
        return build_gates(self.cfg.zones)

    def _build_labels(self) -> list[str]:
        zones = self.cfg.zones
        if zones.mode == "hands":
            return [zones.left_key, zones.right_key]
        if zones.simple:
            return [zones.simple_key] * zones.count
        return list(zones.keys)

    def _build_key_state(self) -> output_mod.KeyState:
        assert self.backend is not None
        if self.mode == "hands":
            codes = [keymap.key_code(self.cfg.zones.left_key),
                     keymap.key_code(self.cfg.zones.right_key)]
            return output_mod.KeyState(self.backend, codes)
        codes = [keymap.key_code(k) for k in self.cfg.zones.keys]
        simple = keymap.key_code(self.cfg.zones.simple_key) if self.cfg.zones.simple else None
        return output_mod.KeyState(self.backend, codes, simple)

    # -- lifecycle --------------------------------------------------------

    def _open(self) -> None:
        self._install_sighup()
        if self.backend is None:
            self.backend = output_mod.build_backend(self.cfg)
        self.key_state = self._build_key_state()
        self.camera.open()
        self.tracker.open()

    def _close(self) -> None:
        if self.key_state is not None:
            self.key_state.release_all()
        if self.backend is not None:
            self.backend.close()
        self.side.close()
        self.tracker.close()
        self.camera.close()
        self.preview.close()
        self._restore_sighup()

    def _install_sighup(self) -> None:
        if not hasattr(signal, "SIGHUP"):
            return
        try:
            self._previous_sighup = signal.signal(signal.SIGHUP, self._on_sighup)
        except (ValueError, OSError):  # not the main thread
            self._previous_sighup = None
        if hasattr(signal, "SIGTERM"):
            try:
                self._previous_sigterm = signal.signal(signal.SIGTERM, self._on_sigterm)
            except (ValueError, OSError):
                self._previous_sigterm = None

    def _restore_sighup(self) -> None:
        for signum, previous in (
            (getattr(signal, "SIGHUP", None), self._previous_sighup),
            (getattr(signal, "SIGTERM", None), self._previous_sigterm),
        ):
            if signum is None or previous is None:
                continue
            try:
                signal.signal(signum, previous)
            except (ValueError, OSError):
                pass
        self._previous_sighup = None
        self._previous_sigterm = None

    def _on_sighup(self, *_: object) -> None:
        self._reload_requested = True

    def _on_sigterm(self, *_: object) -> None:
        self._stop_requested = True

    def run(self) -> int:
        """Run until the user quits. Returns a process exit code."""

        try:
            self._open()
        except (CameraError, ModelError, output_mod.OutputError) as exc:
            print(f"aircam: {exc}")
            self._close()
            return 2

        try:
            while True:
                if self._stop_requested:
                    self._status = "stopped"
                    break
                frame = self.camera.read()
                if frame is None:
                    if self._reconnect():
                        continue
                    self._status = "end of stream"
                    break
                self._empty_reconnects = 0
                now = frame.timestamp
                self._fps.append(now)
                blobs = ()
                if self.tab == "side":
                    # The side tab replaces the front detection for this frame
                    # instead of running alongside it: frame differencing is
                    # cheap, and the landmark model has nothing to add to an
                    # edge-on hand. The front path below is untouched.
                    started = time.perf_counter()
                    blobs = self.side.detect(frame.image, now)
                    self._inference_ms = (time.perf_counter() - started) * 1000.0
                    hands = []
                    hand = None
                    self._maybe_reload(now)
                    zones = self._side_zones(blobs, now)
                else:
                    started = time.perf_counter()
                    # The skeleton is only needed when the preview will draw it.
                    hands = self.tracker.detect(
                        frame.image, now,
                        landmarks=self.preview_enabled and self.cfg.ui.show_skeleton,
                    )
                    self._inference_ms = (time.perf_counter() - started) * 1000.0
                    self._maybe_reload(now)
                    hand = pick_hand(hands)
                    if self.calibration.active:
                        if hand is not None and not hand.stale:
                            self.calibration.add(hand.palm_y)
                        if self.calibration.remaining <= 0:
                            self._finish_calibration()

                    zones = self._zones_for(hands, hand, now)
                if self.key_state is not None and not self.paused:
                    self.key_state.apply(zones)
                    self._latency.append((time.monotonic() - now) * 1000.0)

                if not self._handle_preview(
                    frame.image, hands, hand, zones, now, blobs
                ):
                    break
                self._maybe_report_stats(now)
        except KeyboardInterrupt:
            return 130
        finally:
            self._close()
        return 0

    # -- per-frame --------------------------------------------------------

    def _zones_for(self, hands, hand, now: float) -> set[int]:
        if self.paused:
            return set()
        if self.mode == "hands":
            left, right = split_hands(hands)
            if self.cfg.zones.mirror:
                left, right = right, left
            # Only the highest hand drives input, so the other key stays up.
            driving = pick_hand([h for h in (left, right) if h is not None])
            return self.gates.update(
                driving.palm_y if driving is not None and driving is left else None,
                driving.palm_y if driving is not None and driving is right else None,
                now,
            )
        # Rows mode tracks every hand all the time and feeds the highest one to
        # the mapper; the rest are still drawn. Re-picking here keeps the rule
        # in one place even when the caller passes a different hand.
        driving = pick_hand(hands) or hand
        return self.mapper.update(driving.palm_y if driving is not None else None, now)

    def _side_zones(self, blobs, now: float) -> set[int]:
        """Zones for the side tab: only the highest moving blob drives a key."""

        if self.paused:
            return set()
        driving = pick_blob(list(blobs))
        return self.side_mapper.update(
            driving.y if driving is not None else None, now
        )

    def _handle_preview(self, image, hands, hand, zones: set[int], now: float,
                        blobs=()) -> bool:
        if not self.preview_enabled:
            return True

        fps = 0.0
        if len(self._fps) > 1:
            span = self._fps[-1] - self._fps[0]
            if span > 0:
                fps = (len(self._fps) - 1) / span

        # Poll the window on every frame so pause/quit react at camera rate,
        # but only redraw at ui.preview_fps. Drawing and imshow are the most
        # expensive part of the loop and add nothing to input latency.
        redraw = self._preview_due(now)
        if redraw:
            notice = self._notice if now < self._notice_until else ""
            if self.calibration.active:
                notice = (
                    "calibrating: sweep your hand up and down "
                    f"({self.calibration.remaining:.1f}s)"
                )

            # The preview must always show where the hands are believed to be,
            # even after they have been out of view long enough for the input
            # path to release them, so the last known hands are drawn as ghosts.
            shown = tuple(hands)
            if not shown:
                ghosts = getattr(self.tracker, "ghosts", None)
                if callable(ghosts):
                    shown = tuple(ghosts())

            state = OverlayState(
                fps=fps,
                inference_ms=self._inference_ms,
                hand=hand,
                hands=shown,
                zone=(self.side_mapper.zone if self.tab == "side"
                      else self.mapper.zone if self.mode == "rows" else None),
                held=tuple(sorted(zones)),
                key_labels=tuple(self.labels),
                notice=notice,
                error=self._error,
                paused=self.paused,
                backend=self.cfg.output.backend,
                mode=self.mode,
                thresholds=(self.gates.left.threshold, self.gates.right.threshold),
                tab=self.tab,
                tabs=TABS,
                blobs=tuple(blobs),
            )
            image = render(
                image, self.side_mapper if self.tab == "side" else self.mapper,
                state, self.labels, self.cfg.ui.show_skeleton,
                mode=self.mode, tab=self.tab,
            )
            result = self.preview.show(image)
        else:
            result = self.preview.poll()
        if not result.open:
            return False

        key = result.key
        if key is None:
            return True
        # The virtual keyboard types into whatever window has focus, and the
        # preview window usually does. Without this filter, remapping a row onto
        # a preview control would freeze the engine the moment the hand reached
        # that row.
        if self._is_air_key(key):
            return True
        if key in QUIT_KEYS:
            return False
        if key in PAUSE_KEYS:
            self.paused = not self.paused
            if self.paused:
                self.mapper.reset()
                self.gates.reset()
                self.side_mapper.reset()
                if self.key_state is not None:
                    self.key_state.release_all()
        elif key == TAB_KEY:
            self._switch_tab()
        elif key == SKELETON_KEY:
            self.cfg.ui.show_skeleton = not self.cfg.ui.show_skeleton
            self._set_notice(
                f"skeleton {'on' if self.cfg.ui.show_skeleton else 'off'}", now
            )
        elif key == MIRROR_KEY and self.mode == "hands":
            self.cfg.zones.mirror = not self.cfg.zones.mirror
            self._status = f"mirror {'on' if self.cfg.zones.mirror else 'off'}"
        elif key == CALIBRATE_KEY:
            if self.calibration.active:
                self._finish_calibration()
            else:
                self.calibration.start()
        return True

    def _set_notice(self, text: str, now: float | None = None) -> None:
        """Show a bottom-left notice for a moment, then let it fade out."""

        self._notice = text
        self._notice_until = (time.monotonic() if now is None else now) + NOTICE_SECONDS

    def _switch_tab(self) -> None:
        """Swap between the front and side tabs without leaving a key down."""

        index = TABS.index(self.tab) if self.tab in TABS else 0
        self.tab = TABS[(index + 1) % len(TABS)]
        self.mapper.reset()
        self.gates.reset()
        self.side_mapper.reset()
        self.side.reset()
        if self.key_state is not None:
            self.key_state.release_all()
        self._status = f"tab: {self.tab}"

    def _is_air_key(self, key: str) -> bool:
        """True when this character is one aircam itself sends as air input."""

        if len(key) != 1:
            return False
        try:
            return keymap.key_code(key) in self._air_codes
        except KeyError:
            return False

    def _preview_due(self, now: float) -> bool:
        if not self._preview_open:
            self._preview_open = True
            self._preview_deadline = now
        rate = self.cfg.ui.preview_fps
        if rate <= 0.0:
            # 0 means "as fast as the loop runs".
            return True
        if now < self._preview_deadline:
            return False
        self._preview_deadline = now + 1.0 / rate
        return True

    def _maybe_report_stats(self, now: float) -> None:
        """Print a one-line rate/latency summary every second when asked."""

        if not self.cfg.ui.stats:
            return
        if now < self._stats_deadline:
            return
        self._stats_deadline = now + 1.0
        latency = sorted(self._latency)
        median = latency[len(latency) // 2] if latency else 0.0
        fps = 0.0
        if len(self._fps) > 1:
            span = self._fps[-1] - self._fps[0]
            if span > 0:
                fps = (len(self._fps) - 1) / span
        print(
            f"aircam: {fps:5.1f} fps  inference {self._inference_ms:5.1f} ms  "
            f"frame->key {median:5.1f} ms",
            flush=True,
        )

    # -- calibration ------------------------------------------------------

    def _finish_calibration(self) -> None:
        if self.mode == "hands":
            threshold = self.calibration.threshold()
            if threshold is None:
                self._set_notice("calibration failed: move your hand further")
                return
            self.cfg.zones.threshold = threshold
            self.gates.left.threshold = threshold
            self.gates.right.threshold = threshold
            self.gates.reset()
            try:
                path = self.cfg.save()
                self._set_notice(f"threshold {threshold:.2f}, saved to {path}")
            except OSError as exc:
                self._set_notice(f"threshold {threshold:.2f}, save failed: {exc}")
            return

        result = self.calibration.finish()
        if result is None:
            self._set_notice("calibration failed: move your hand further")
            return
        top, bottom = result
        self.cfg.zones.top = top
        self.cfg.zones.bottom = bottom
        self.mapper.top = top
        self.mapper.bottom = bottom
        self.mapper.reset()
        try:
            path = self.cfg.save()
            self._set_notice(f"calibrated {top:.2f}-{bottom:.2f}, saved to {path}")
        except OSError as exc:
            self._set_notice(f"calibrated {top:.2f}-{bottom:.2f}, save failed: {exc}")

    # -- camera recovery --------------------------------------------------

    def _reconnect(self) -> bool:
        """Reopen the camera after a dropped stream, like dirtnithm's process retry."""

        if not getattr(self.camera, "reconnectable", False):
            return False
        attempts = self.cfg.camera.reconnect_attempts
        # A camera that keeps opening but never yields a frame must not spin
        # forever: cap the whole recovery at the configured attempt count.
        if self._empty_reconnects >= attempts:
            return False
        for attempt in range(1, attempts + 1):
            self._empty_reconnects += 1
            self._status = f"camera lost, reconnecting {attempt}/{attempts}"
            time.sleep(self.cfg.camera.reconnect_delay)
            try:
                self.camera.close()
                self.camera.open()
                self.tracker.reset()
                self.mapper.reset()
                self.gates.reset()
                self.side_mapper.reset()
                self.side.reset()
                if self.key_state is not None:
                    self.key_state.release_all()
            except CameraError as exc:
                self._error = str(exc)
                continue
            self._error = ""
            self._status = "camera reconnected"
            return True
        return False

    # -- live reload ------------------------------------------------------

    def _config_mtime(self) -> float:
        path = self.cfg.path
        if path is None:
            return 0.0
        try:
            return Path(path).stat().st_mtime
        except OSError:
            return 0.0

    def _maybe_reload(self, now: float) -> None:
        if now < self._reload_check:
            return
        self._reload_check = now + RELOAD_INTERVAL
        mtime = self._config_mtime()
        changed = mtime and mtime != self._config_stamp
        if not (self._reload_requested or changed):
            return
        self._reload_requested = False
        self._config_stamp = mtime
        try:
            fresh = config_mod.load(self.cfg.path)
        except (OSError, ValueError) as exc:
            self._status = f"reload failed: {exc}"
            return
        self._apply_reload(fresh)
        self._status = "config reloaded"

    def _apply_reload(self, fresh: Config) -> None:
        self.cfg.zones = fresh.zones
        self.cfg.side = fresh.side
        self.side.cfg = fresh.side
        self.cfg.tracking.smoothing = fresh.tracking.smoothing
        self.cfg.tracking.fast_motion = fresh.tracking.fast_motion
        self.cfg.tracking.hold_frames = fresh.tracking.hold_frames
        self.cfg.tracking.still_hold_frames = fresh.tracking.still_hold_frames
        self.cfg.tracking.ghost_frames = fresh.tracking.ghost_frames
        self.cfg.tracking.pad = fresh.tracking.pad
        self.cfg.tracking.min_joints = fresh.tracking.min_joints
        self.cfg.tracking.motion = fresh.tracking.motion
        set_motion = getattr(self.tracker, "set_motion", None)
        if callable(set_motion):
            set_motion(fresh.tracking.motion)
        self.cfg.tracking.hand = fresh.tracking.hand
        self.cfg.tracking.rotate = fresh.tracking.rotate
        self.cfg.tracking.sideways = fresh.tracking.sideways
        self.cfg.ui.show_skeleton = fresh.ui.show_skeleton
        self._air_codes = self._collect_air_codes()
        self.mapper = self._build_mapper()
        self.side_mapper = self._build_mapper()
        self.gates = self._build_gates()
        self.labels = self._build_labels()
        if self.key_state is not None:
            self.key_state.release_all()
        self.key_state = self._build_key_state()
