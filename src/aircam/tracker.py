"""Hand tracking through MediaPipe's HandLandmarker task.

Only the palm centre is needed for air input, but the landmarks are kept so the
preview can draw a skeleton. MediaPipe is imported lazily and its chatty native
logging is silenced, because the CLI prints a clean status block instead.
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import DEFAULT_MODEL_SHA256, DEFAULT_MODEL_URL, TrackingConfig
from .motion import HandMotion
from .util import silenced_stderr as _silenced_stderr

# Landmarks averaged for the palm centre: wrist, then the four finger bases.
PALM_LANDMARKS = (0, 5, 9, 13, 17)
# How many landmarks the model reports for one hand.
JOINT_TOTAL = 21
# A landmark is only counted as a real joint when the model is at least this
# confident it is present and visible. The presence/visibility fields are
# optional in the task result, so a missing value counts as present (older
# models do not fill them in).
JOINT_CONFIDENCE = 0.5
CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


class ModelError(RuntimeError):
    """Raised when the landmark model is missing and cannot be fetched."""


@dataclass
class Hand:
    """One tracked hand in normalised image coordinates."""

    palm_x: float
    palm_y: float
    scale: float
    landmarks: list[tuple[float, float]]
    label: str
    score: float
    # No fresh landmark detection: position is locally tracked or predicted.
    stale: bool = False
    # Unreliable candidates remain visible but cannot generate keyboard input.
    weak: bool = False
    # Supported by current-frame optical flow near a previously detected palm.
    # Unlike a blind prediction, this can compete with a fresh hand by height.
    motion: bool = False

    def bounds(self) -> tuple[float, float, float, float]:
        xs = [p[0] for p in self.landmarks]
        ys = [p[1] for p in self.landmarks]
        return min(xs), min(ys), max(xs), max(ys)


def _joint_count(points) -> int:
    """How many of the 21 landmarks the model is confident about.

    ``presence`` and ``visibility`` are optional per landmark. A point with no
    score counts as present, because the shipped model does not always fill
    them in; a point the model explicitly scores low does not, which is what
    separates a real hand from a chair edge reported as one.
    """

    count = 0
    for point in points:
        presence = getattr(point, "presence", None)
        visibility = getattr(point, "visibility", None)
        if presence is not None and presence < JOINT_CONFIDENCE:
            continue
        if visibility is not None and visibility < JOINT_CONFIDENCE:
            continue
        count += 1
    return count


def model_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_model(path: Path, url: str = DEFAULT_MODEL_URL, sha256: str | None = None,
                 quiet: bool = False) -> Path:
    """Return a verified model path, downloading it once when missing."""

    expected = DEFAULT_MODEL_SHA256 if sha256 is None else sha256
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    if not quiet:
        print(f"downloading hand landmark model to {path}", file=sys.stderr)
    try:
        with urllib.request.urlopen(url, timeout=60) as response, tmp.open("wb") as out:
            while True:
                chunk = response.read(1 << 16)
                if not chunk:
                    break
                out.write(chunk)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise ModelError(
            f"cannot download the hand model from {url}: {exc}\n"
            "Download it manually and point tracking.model at it."
        ) from exc
    if expected and model_sha256(tmp) != expected:
        tmp.unlink(missing_ok=True)
        raise ModelError("downloaded hand model failed its checksum")
    tmp.replace(path)
    return path


class HandTracker:
    """Wraps a MediaPipe HandLandmarker in VIDEO mode with EMA smoothing."""

    def __init__(self, cfg: TrackingConfig, model_path: Path, quiet: bool = False) -> None:
        self.cfg = cfg
        self.model_path = Path(model_path)
        self._quiet = quiet
        self._landmarker = None
        self._mp = None
        self._smoothed: dict[str, tuple[float, float]] = {}
        self._last_ts_ms = -1
        # Rotation offset that last produced a hand, so a sideways hand is found
        # on the first pass instead of after two wasted ones.
        self._orientation = 0
        self._idle_frames = 0
        # Last solid detection per hand and how many frames it has been missing,
        # used to hold a fast hand over a brief miss.
        self._last_hand: dict[str, Hand] = {}
        self._missing: dict[str, int] = {}
        # Consecutive frames the plain pass found nothing, which drives the
        # retry backoff independently of whether a retry then succeeded.
        self._base_misses = 0
        # Motion per hand as a per-frame step, which is what the guess uses: it
        # is frame-rate independent and lets a flick keep travelling for the
        # whole hold window instead of only the time that has elapsed.
        self._step: dict[str, tuple[float, float]] = {}
        self._seen_at: dict[str, float] = {}
        # Local optical flow around each hand's last palm, so a hand the
        # landmark model drops mid-move is followed by what the pixels actually
        # did instead of by a blind prediction. Seeded only by real detections.
        self._motion = HandMotion() if cfg.motion else None

    def open(self) -> "HandTracker":
        if not self.model_path.exists():
            raise ModelError(
                f"hand model not found at {self.model_path}. "
                "Run 'aircam download-model' first."
            )
        os.environ.setdefault("GLOG_minloglevel", "3")
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        try:
            with _silenced_stderr():
                import mediapipe as mp
                from mediapipe.tasks.python import BaseOptions, vision
        except ImportError as exc:  # pragma: no cover - depends on install
            raise ModelError(
                "mediapipe is not installed. Run 'pip install mediapipe'."
            ) from exc

        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(self.model_path),
                delegate=(
                    BaseOptions.Delegate.GPU
                    if self.cfg.delegate == "gpu"
                    else BaseOptions.Delegate.CPU
                ),
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=self.cfg.num_hands,
            min_hand_detection_confidence=self.cfg.min_detection_confidence,
            min_hand_presence_confidence=self.cfg.min_presence_confidence,
            min_tracking_confidence=self.cfg.min_tracking_confidence,
        )
        with _silenced_stderr():
            self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._mp = mp
        return self

    def _to_rgb(self, image_bgr: np.ndarray) -> np.ndarray:
        """BGR to contiguous RGB, downscaled when the frame is larger than needed.

        Inference cost scales with pixel count, so a large capture is fed to the
        model at ``tracking.max_width`` (320 by default). The landmark
        coordinates are normalised, so downscaling does not change them.

        ``cv2.cvtColor`` is used instead of a channel slice: the slice copies
        through a strided view and costs ~0.4 ms even at 320x240, while
        cvtColor is ~0.01 ms and already returns a contiguous array.
        """

        image = image_bgr
        limit = self.cfg.max_width
        if limit and image.shape[1] > limit:
            scale = limit / float(image.shape[1])
            size = (limit, max(1, int(round(image.shape[0] * scale))))
            # NEAREST is enough for a height-only signal and is ~2x faster than
            # AREA at these sizes; the model does its own internal resampling.
            image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # -- orientation ------------------------------------------------------

    @staticmethod
    def _rotate(image: np.ndarray, degrees: int) -> np.ndarray:
        if degrees == 90:
            return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        if degrees == 180:
            return cv2.rotate(image, cv2.ROTATE_180)
        if degrees == 270:
            return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return image

    @staticmethod
    def _unrotate(x: float, y: float, degrees: int) -> tuple[float, float]:
        """Map a normalised point from a rotated frame back to the original.

        ``cv2.ROTATE_90_CLOCKWISE`` puts original column 0 along rotated row 0,
        so the inverse swaps the axes and flips one of them.
        """

        if degrees == 90:
            return y, 1.0 - x
        if degrees == 180:
            return 1.0 - x, 1.0 - y
        if degrees == 270:
            return 1.0 - y, x
        return x, y

    def _detect_once(self, image_bgr: np.ndarray, timestamp: float,
                     degrees: int, pad: float = 0.0) -> list[tuple[list[tuple[float, float]], object, int]]:
        """Run one detection pass on a frame rotated by ``degrees``.

        ``pad`` adds a replicated border before detection. A hand held close to
        the camera fills the frame, and the palm detector needs margin around a
        hand to find it, so a cropped hand is missed without the border. The
        landmark coordinates are mapped back onto the unpadded frame, so callers
        never see the border.

        Returns ``(points, handedness, joints)`` where ``joints`` counts the
        landmarks the model is actually confident about. A chair edge or a
        sleeve can be reported as a hand with only a few points placed; a real
        hand has most of its joints, which is what separates the two.
        """

        rotated = self._rotate(image_bgr, degrees)
        rgb = self._to_rgb(rotated)
        height, width = rgb.shape[:2]
        if pad > 0.0:
            # Pad after the downscale, or the border would be resized away with
            # the rest of the frame.
            top = bottom = max(1, int(round(height * pad)))
            left = right = max(1, int(round(width * pad)))
            rgb = cv2.copyMakeBorder(
                rgb, top, bottom, left, right, cv2.BORDER_REPLICATE
            )
        else:
            top = left = 0
        canvas_h, canvas_w = rgb.shape[:2]
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts_ms = int(timestamp * 1000)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms
        with _silenced_stderr():
            result = self._landmarker.detect_for_video(mp_image, ts_ms)
        found = []
        for points, handedness in zip(result.hand_landmarks, result.handedness):
            mapped = [
                (
                    (p.x * canvas_w - left) / width,
                    (p.y * canvas_h - top) / height,
                )
                for p in points
            ]
            found.append((mapped, handedness, _joint_count(points)))
        return found

    def _resolve_identity(self, hands: list[Hand]) -> None:
        """Keep left/right identity continuous when the hands cross heights.

        MediaPipe labels handedness per frame, and when two hands cross heights
        the labels can swap: the hand that was on the left is suddenly reported
        as the right one. The hold-over, flow and smoothing state is keyed by
        label, so a swap hands one hand's history to the other, which reads as a
        jump and loses whichever hand was actually being followed.

        Hands do not swap sides when they cross heights, so image x is the
        stable anchor: the leftmost hand is the left one. The labels are only
        overridden when the two hands are clearly separated in x, so hands
        stacked behind each other keep whatever the model reported.
        """

        if len(hands) != 2:
            return
        first, second = hands
        if {first.label, second.label} != {"left", "right"}:
            return
        if abs(first.palm_x - second.palm_x) < 0.05:
            return
        leftmost, rightmost = sorted(hands, key=lambda h: h.palm_x)
        if leftmost.label != "left":
            leftmost.label, rightmost.label = "left", "right"

    def detect(self, image_bgr: np.ndarray, timestamp: float,
               landmarks: bool = True) -> list[Hand]:
        """Run detection on one BGR frame and return smoothed hands.

        ``landmarks=False`` skips building the 21-point list for the preview.
        Only the palm height drives input, so the full skeleton is dead weight
        on the hot path.

        A camera beside the player sees the hand edge-on, and the landmark model
        is trained on roughly upright hands, so an edge-on hand is often missed
        completely. When a pass finds nothing the frame is retried turned 90 and
        270 degrees, which presents the same hand to the model the way it
        expects. The retry only runs on an empty result, so a hand that is
        already visible keeps the single-pass latency. The offset that worked is
        remembered and tried first next time, so a player who stays sideways pays
        for one pass, not three.
        """

        if self._landmarker is None or self._mp is None:
            raise RuntimeError("HandTracker.open() must be called first")

        # Flow is advanced before detection so it can be seeded with this
        # frame's palms afterwards, and so a hand missed this frame already has
        # a displacement measured from the previous one.
        flow = self._motion.update(image_bgr) if self._motion is not None else {}

        base = self.cfg.rotate
        used = (base + self._orientation) % 360
        found = self._detect_once(image_bgr, timestamp, used)
        # The backoff counts frames the plain pass missed, not frames that ended
        # up empty: a retry that succeeds still means the plain pass is blind,
        # and counting it as a hit would keep the retries running forever.
        self._base_misses = 0 if found else self._base_misses + 1
        recent = self._base_misses < 6
        if not found and self.cfg.pad > 0.0 and (recent or self._base_misses % 8 == 0):
            # A hand held close to the camera fills the frame and is cropped by
            # it, which the palm detector cannot handle. Repeating the same pass
            # with a replicated border gives it the margin it needs.
            found = self._detect_once(image_bgr, timestamp, used, pad=self.cfg.pad)
        # Then the sideways passes: an edge-on hand is what the landmark model is
        # worst at, so present it turned 90/270.
        if not found and self.cfg.sideways and (recent or self._base_misses % 4 == 0):
            tried = {self._orientation}
            for extra in (0, 90, 270):
                if extra in tried:
                    continue
                tried.add(extra)
                used = (base + extra) % 360
                found = self._detect_once(image_bgr, timestamp, used)
                if found:
                    self._orientation = extra
                    break

        if found:
            self._idle_frames = 0
        else:
            # Nothing anywhere: count the miss and, after a while, forget the
            # remembered offset so the cheap upright pass is tried first again.
            self._idle_frames += 1
            if self._idle_frames > 6:
                self._orientation = 0

        hands: list[Hand] = []
        for points_raw, handedness, joints in found:
            label = "any"
            score = 0.0
            if handedness:
                label = (handedness[0].category_name or "any").lower()
                score = float(handedness[0].score)
            if self.cfg.hand != "any" and label != self.cfg.hand:
                continue
            # Palm centre straight from the raw points: averaging five of them
            # avoids materialising the whole point list when it is unused.
            palm_x = sum(points_raw[i][0] for i in PALM_LANDMARKS) / len(PALM_LANDMARKS)
            palm_y = sum(points_raw[i][1] for i in PALM_LANDMARKS) / len(PALM_LANDMARKS)
            span = max(
                max(p[0] for p in points_raw) - min(p[0] for p in points_raw),
                max(p[1] for p in points_raw) - min(p[1] for p in points_raw),
            )
            sx, sy = self._unrotate(float(palm_x), float(palm_y), used)
            points = list(points_raw) if landmarks else []
            if points:
                points = [self._unrotate(x, y, used) for x, y in points]
            # A detection with only a handful of joints is something that looks
            # hand-shaped but is not a hand (a chair edge, a sleeve). It is kept
            # and drawn, but it must not drive the input while a real hand is in
            # view, so it is flagged weak rather than dropped.
            few_joints = joints < JOINT_TOTAL * self.cfg.min_joints
            hands.append(
                Hand(
                    palm_x=sx,
                    palm_y=sy,
                    scale=float(span),
                    landmarks=points,
                    label=label,
                    score=score,
                    # Too small to trust for input, but still a hand: keep it so
                    # the preview can mark it instead of silently dropping it.
                    weak=span < self.cfg.min_hand_scale or few_joints,
                )
            )
        # Labels can swap when the hands cross; settle identity before the
        # per-label history is updated, so each label keeps following the same
        # physical hand instead of inheriting the other one's last position.
        self._resolve_identity(hands)
        for hand in hands:
            key = hand.label if hand.label != "any" else "hand"
            # Smooth after identity is settled, or a swapped label would blend
            # one hand's position into the other's history.
            hand.palm_x, hand.palm_y = self._smooth(key, hand.palm_x, hand.palm_y)
            self._remember(key, hand, timestamp)
            if self._motion is not None:
                self._motion.seed(key, hand.palm_x, hand.palm_y, hand.scale)
        seen = {h.label if h.label != "any" else "hand" for h in hands}
        if self._motion is not None:
            self._motion.retain(set(self._last_hand))
        hands.extend(self._held_over(seen, landmarks, flow))
        hands.sort(key=lambda h: h.palm_x)
        return hands

    def _held_over(self, seen: set[str], landmarks: bool,
                   flow: dict[str, object] | None = None) -> list[Hand]:
        """Guess where a missed hand is, from where it was and how it moved.

        A hand moving fast is blurred and the landmark model drops it for a
        frame or two. Freezing it there reads as the input stuttering, and
        releasing it reads as a dropped note, so the last position is carried
        forward along its last motion for ``tracking.hold_frames`` frames.

        Motion wins over position, and observed motion wins over prediction:
        when ``tracking.motion`` is on, local optical flow around the last palm
        reports what the pixels actually did this frame, which follows a flick
        through the frames the landmark model misses it. Only when flow has no
        confident answer does the last per-frame step get replayed, so a hand
        that was still stays still and a hand that was flicking keeps flicking
        at the speed it had.
        """

        flow = flow or {}
        still_limit = max(max(0, int(self.cfg.hold_frames)),
                          int(self.cfg.still_hold_frames))
        held: list[Hand] = []
        for key in list(self._last_hand):
            if key in seen:
                self._missing.pop(key, None)
                continue
            self._missing[key] = self._missing.get(key, 0) + 1
            previous = self._last_hand[key]
            missed = self._missing[key]
            observed = flow.get(key)
            if observed is not None:
                # Current-frame flow: advance by exactly what the pixels moved,
                # including a confident zero, and remember it for later frames.
                step_x, step_y = float(observed.dx), float(observed.dy)
                self._step[key] = (step_x, step_y)
                advance = 1
                tracked = True
            else:
                step_x, step_y = self._step.get(key, (0.0, 0.0))
                advance = min(missed, max(1, int(self.cfg.hold_frames)))
                tracked = False
            # A hand that was still can be held far longer than a moving one:
            # freezing it cannot be wrong, and an idle hand resting low or at the
            # edge of the frame is exactly the one the detector keeps losing.
            still = max(abs(step_x), abs(step_y)) < self.cfg.fast_motion * 0.2
            limit = still_limit if still else max(0, int(self.cfg.hold_frames))
            if missed > limit:
                # Stop feeding the input path, but keep the last known position
                # so the preview can still draw where the hand is believed to
                # be until ``ghost_frames`` runs out.
                self._smoothed.pop(key, None)
                if missed > max(limit, int(self.cfg.ghost_frames)):
                    self._last_hand.pop(key, None)
                    self._missing.pop(key, None)
                    self._step.pop(key, None)
                    self._seen_at.pop(key, None)
                continue
            x = min(1.0, max(0.0, previous.palm_x + step_x * advance))
            y = min(1.0, max(0.0, previous.palm_y + step_y * advance))
            held.append(
                Hand(
                    palm_x=x,
                    palm_y=y,
                    scale=previous.scale,
                    landmarks=previous.landmarks if landmarks else [],
                    label=previous.label,
                    score=previous.score,
                    stale=True,
                    weak=previous.weak,
                    motion=tracked,
                )
            )
        return held

    def _smooth(self, key: str, x: float, y: float) -> tuple[float, float]:
        alpha = self.cfg.smoothing
        previous = self._smoothed.get(key)
        if previous is not None and alpha > 0.0:
            # A fast sweep must not trail the hand: past ``fast_motion`` the
            # position is taken raw, so the key lands where the hand is now
            # instead of a few frames behind it.
            step = max(abs(x - previous[0]), abs(y - previous[1]))
            if step < self.cfg.fast_motion:
                value = (
                    previous[0] + (x - previous[0]) * (1.0 - alpha),
                    previous[1] + (y - previous[1]) * (1.0 - alpha),
                )
            else:
                value = (x, y)
        else:
            value = (x, y)
        self._smoothed[key] = value
        return value

    def _remember(self, key: str, hand: Hand, now: float) -> None:
        """Keep the last solid detection and the motion it arrived with.

        The per-frame step is what lets a hand that vanishes mid-flick be
        guessed forward instead of frozen: a hand that was still has a zero
        step and stays still, a hand that was moving keeps moving for the hold
        window at the speed it had when it was last seen.
        """

        previous = self._last_hand.get(key)
        seen_at = self._seen_at.get(key)
        if previous is not None and seen_at is not None and now > seen_at:
            self._step[key] = (
                hand.palm_x - previous.palm_x,
                hand.palm_y - previous.palm_y,
            )
        elif key not in self._step:
            self._step[key] = (0.0, 0.0)
        self._last_hand[key] = hand
        self._seen_at[key] = now
        self._missing.pop(key, None)

    def ghosts(self) -> list[Hand]:
        """Last known hands, however long ago they were seen.

        Used only for drawing: the preview should always show where the hands
        are believed to be, even after they have been out of view long enough
        that the input path has released them.
        """

        return [
            Hand(
                palm_x=hand.palm_x,
                palm_y=hand.palm_y,
                scale=hand.scale,
                landmarks=list(hand.landmarks),
                label=hand.label,
                score=hand.score,
                stale=True,
                weak=hand.weak,
            )
            for hand in self._last_hand.values()
        ]

    def set_motion(self, enabled: bool) -> None:
        """Turn local optical-flow tracking on or off at runtime."""

        if enabled and self._motion is None:
            self._motion = HandMotion()
        elif not enabled and self._motion is not None:
            self._motion.reset()
            self._motion = None

    def reset(self) -> None:
        self._smoothed.clear()
        self._last_ts_ms = -1
        self._orientation = 0
        self._idle_frames = 0
        self._base_misses = 0
        self._last_hand.clear()
        self._missing.clear()
        self._step.clear()
        self._seen_at.clear()
        if self._motion is not None:
            self._motion.reset()

    def close(self) -> None:
        if self._landmarker is not None:
            with _silenced_stderr():
                self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "HandTracker":
        return self.open()

    def __exit__(self, *exc: object) -> None:
        self.close()


def pick_hand(hands: list[Hand]) -> Hand | None:
    """Choose the hand that should drive the zones: the highest one.

    With one hand this is trivial. With several, the one held highest wins and
    the lower hands are ignored entirely, which matches how players reach for
    high air notes and stops a lower hand from taking the row.

    Height is the primary key, so a hand the landmark model briefly dropped
    still keeps the row it was holding: during a height crossing the model often
    loses one hand, and letting the lower one take over there is exactly what
    made the row jump. Reliability only breaks ties: an unreliable candidate
    (weak) loses to a solid one, and a blind prediction loses to a hand that
    current-frame optical flow is actually following.
    """

    if not hands:
        return None
    return min(hands, key=lambda h: (h.weak, h.palm_y, h.stale and not h.motion))


def describe(hand: Hand) -> str:
    return (
        f"{hand.label} hand at x={hand.palm_x:.2f} y={hand.palm_y:.2f} "
        f"(scale {hand.scale:.2f})"
    )


def warmup(model_path: Path, quiet: bool = False) -> float:
    """Time a single dummy detection, used by ``aircam doctor``."""

    cfg = TrackingConfig()
    start = time.perf_counter()
    tracker = HandTracker(cfg, model_path, quiet=quiet)
    tracker.open()
    try:
        frame = np.zeros((240, 320, 3), np.uint8)
        tracker.detect(frame, time.monotonic())
    finally:
        tracker.close()
    return time.perf_counter() - start
