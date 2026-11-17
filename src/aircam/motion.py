"""Short-term, palm-local optical flow for already detected hands.

Call ``update(frame)`` first, then ``seed`` for hands detected in that frame.
Subsequent updates report *per-frame* displacement, including confident zero
motion. Missing results mean unknown motion, not a stationary hand. No features
are acquired except by an explicit seed; a failed track needs a new detection.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Motion:
    """Displacement in image coordinates (right/down positive) and inlier count."""

    dx: float
    dy: float
    support: int


class HandMotion:
    """Track at most 20 local corners per explicitly seeded hand key.

    Coordinates and scale passed to :meth:`seed` are normalised to the original
    image, as are the returned dx/dy. Frame size changes discard all tracks.
    """

    def __init__(self) -> None:
        self._gray: np.ndarray | None = None
        self._shape: tuple[int, int] | None = None
        self._points: dict[str, np.ndarray] = {}

    def update(self, image_bgr: np.ndarray) -> dict[str, Motion]:
        """Advance seeded features onto this frame, returning only reliable flow.

        Both directions of LK are batched across all keys. A missing, ambiguous,
        or disappearing patch drops its features rather than reacquiring nearby
        objects. The current gray frame is saved even if no motion is reliable.
        """

        height, width = image_bgr.shape[:2]
        image = image_bgr
        if width > 320:
            image = cv2.resize(
                image, (320, max(1, round(height * 320 / width))),
                interpolation=cv2.INTER_AREA,
            )
        # cvtColor without a destination allocates an owned, contiguous array:
        # never retain a view of a capture buffer which the camera can mutate.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        previous = self._gray
        shape = (height, width)
        self._gray = gray
        resized = self._shape != shape
        self._shape = shape
        if previous is None or resized or previous.shape != gray.shape:
            self._points.clear()
            return {}
        if not self._points:
            return {}

        groups = list(self._points.items())
        old = np.concatenate([points for _, points in groups]).reshape(-1, 1, 2)
        height, width = gray.shape
        dimensions = np.array([width, height], dtype=np.float32)
        params = dict(
            winSize=(15, 15), maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
        )
        # Clear eagerly: every retained point below must pass all checks on this
        # frame. In particular, a failed LK call must not leave stale features.
        self._points.clear()
        try:
            new, status, error = cv2.calcOpticalFlowPyrLK(
                previous, gray, old, None, **params
            )
            if new is None or status is None or error is None:
                return {}
            before = old.reshape(-1, 2)
            after = new.reshape(-1, 2)
            valid = (
                (status.ravel() == 1)
                & np.isfinite(error.ravel()) & (error.ravel() <= 20.0)
                & np.isfinite(after).all(axis=1)
                & (after >= 0).all(axis=1) & (after < dimensions).all(axis=1)
                & (np.abs(after - before) <= 0.35 * dimensions).all(axis=1)
            )
            indices = np.flatnonzero(valid)
            if len(indices) < 4:
                return {}
            # Do not feed failed/nonfinite forward points into the reverse LK.
            back, status, error = cv2.calcOpticalFlowPyrLK(
                gray, previous, new[indices], None, **params
            )
            if back is None or status is None or error is None:
                return {}
            back = back.reshape(-1, 2)
            valid[indices] = (
                (status.ravel() == 1)
                & np.isfinite(error.ravel()) & (error.ravel() <= 20.0)
                & np.isfinite(back).all(axis=1)
                & (back >= 0).all(axis=1) & (back < dimensions).all(axis=1)
                & (np.linalg.norm(back - before[indices], axis=1) <= 1.5)
            )
        except cv2.error:
            # Tiny/resized frames or an unavailable LK result are unknown motion.
            return {}

        motions: dict[str, Motion] = {}
        start = 0
        for key, points in groups:
            end = start + len(points)
            selected = np.flatnonzero(valid[start:end]) + start
            start = end
            if len(selected) < 4:
                continue
            delta = after[selected] - before[selected]
            median = np.median(delta, axis=0)
            # Radial MAD about the median displacement, with a subpixel floor
            # and a hard 2px ceiling so a scattered cloud cannot validate itself.
            residual = np.linalg.norm(delta - median, axis=1)
            tolerance = min(2.0, max(0.75, 3.0 * 1.4826 * float(np.median(residual))))
            coherent = residual <= tolerance
            support = int(np.count_nonzero(coherent))
            if support < max(4, len(selected) // 2 + 1):
                continue
            step = np.median(delta[coherent], axis=0)
            if np.max(np.abs(step) / dimensions) > 0.35:
                continue
            # Suppress LK's numerical jitter, but return a Motion even at rest:
            # callers must be able to replace a stale velocity with zero.
            step[np.abs(step) < 0.05] = 0.0
            dx, dy = step / dimensions
            motions[key] = Motion(float(dx), float(dy), support)
            self._points[key] = np.ascontiguousarray(new[selected[coherent]])
        return motions

    def seed(self, key: str, x: float, y: float, scale: float) -> None:
        """Replace a key's corners near its detected palm on the CURRENT frame.

        Half-widths start at ``clip(scale * .3, .045, .16)`` on the shorter image
        dimension. Account for aspect ratio to prefer a square pixel patch,
        clamping each normalised half-width to the same compact limits. Blank
        patches, invalid coordinates, or calls before update discard this key.
        """

        self._points.pop(key, None)
        if self._gray is None or not np.isfinite([x, y, scale]).all():
            return
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0) or scale <= 0.0:
            return
        height, width = self._gray.shape
        radius = float(np.clip(scale * 0.3, 0.045, 0.16)) * min(width, height)
        half_x = float(np.clip(radius / width, 0.045, 0.16)) * width
        half_y = float(np.clip(radius / height, 0.045, 0.16)) * height
        left = max(0, int(np.floor(x * width - half_x)))
        right = min(width, int(np.ceil(x * width + half_x)))
        top = max(0, int(np.floor(y * height - half_y)))
        bottom = min(height, int(np.ceil(y * height + half_y)))
        if right - left < 3 or bottom - top < 3:
            return
        points = cv2.goodFeaturesToTrack(
            self._gray[top:bottom, left:right], maxCorners=20,
            qualityLevel=0.02, minDistance=4,
        )
        if points is not None and len(points) >= 4:
            points += np.array([left, top], dtype=np.float32)
            self._points[key] = np.ascontiguousarray(points)

    def retain(self, keys: set[str]) -> None:
        """Discard all keys except these; never acquire new keys."""

        self._points = {key: points for key, points in self._points.items() if key in keys}

    def reset(self) -> None:
        """Forget all features and frames; the next update has no motion."""

        self._gray = None
        self._shape = None
        self._points.clear()
