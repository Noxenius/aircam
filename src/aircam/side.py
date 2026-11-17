"""Side tracking: movement instead of hands.

The camera sits beside the player and sees the hand edge-on, which is exactly
where the hand landmark model is weakest. This path ignores the model entirely:
it differences consecutive frames, so anything that moves in front of the camera
counts as input. Only the highest moving blob drives a key, and a blob that
stops moving keeps its last height held for a few frames, so holding still at a
height keeps the key down.

Nothing here is shared with the front detection: it has its own frame history,
its own blobs and its own mapper, so enabling the side tab cannot change what
the hand tracker does.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import SideConfig


@dataclass
class SideBlob:
    """One moving region, in normalised image coordinates."""

    x: float
    y: float
    width: float
    height: float
    area: float
    # No movement this frame: the height is held from the last frame that had
    # movement, which is what keeps a key down while the hand rests.
    stale: bool = False


@dataclass
class SideTracker:
    """Frame-difference motion detector for the sideways camera."""

    cfg: SideConfig = field(default_factory=SideConfig)
    _previous: np.ndarray | None = None
    _last: SideBlob | None = None
    _missing: int = 0

    def detect(self, image_bgr: np.ndarray, timestamp: float = 0.0) -> list[SideBlob]:
        """Return the moving blobs in this frame, highest first.

        A frame with no movement returns the held-over blob for
        ``cfg.hold_frames`` frames, so a hand that stops at a height keeps the
        key it was holding instead of releasing it.
        """

        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        if self.cfg.blur > 1:
            gray = cv2.GaussianBlur(gray, (self.cfg.blur, self.cfg.blur), 0)
        previous = self._previous
        self._previous = gray
        if previous is None or previous.shape != gray.shape:
            return []

        delta = cv2.absdiff(previous, gray)
        _, mask = cv2.threshold(delta, self.cfg.threshold, 255, cv2.THRESH_BINARY)
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        if self.cfg.dilate > 0:
            mask = cv2.dilate(mask, kernel, iterations=self.cfg.dilate)

        height, width = gray.shape[:2]
        total = float(width * height)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        blobs: list[SideBlob] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.cfg.min_area * total:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            blobs.append(
                SideBlob(
                    x=(x + w / 2.0) / width,
                    y=(y + h / 2.0) / height,
                    width=w / width,
                    height=h / height,
                    area=area / total,
                )
            )

        if blobs:
            self._missing = 0
            blobs.sort(key=lambda b: b.y)
            self._last = blobs[0]
            return blobs

        self._missing += 1
        if self._last is not None and self._missing <= max(0, int(self.cfg.hold_frames)):
            held = self._last
            return [
                SideBlob(
                    x=held.x,
                    y=held.y,
                    width=held.width,
                    height=held.height,
                    area=held.area,
                    stale=True,
                )
            ]
        if self._missing > max(0, int(self.cfg.hold_frames)):
            self._last = None
        return []

    @property
    def last(self) -> SideBlob | None:
        return self._last

    def reset(self) -> None:
        self._previous = None
        self._last = None
        self._missing = 0

    def close(self) -> None:
        self.reset()


def pick_blob(blobs: list[SideBlob]) -> SideBlob | None:
    """The blob that drives the input: the highest one that is still moving.

    Two hands in front of a sideways camera produce two blobs. Only the higher
    one may hold a key, which is the same rule the front path uses, so a lower
    hand cannot double a note. A held-over blob loses to a fresh one.
    """

    if not blobs:
        return None
    return min(blobs, key=lambda b: (b.stale, b.y))
