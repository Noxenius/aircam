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
    # Blobs carried over from earlier frames, with how many frames each has been
    # missing. They are tracked one by one so a still hand at the top keeps its
    # height while the other hand keeps moving below it.
    _held: list[tuple[SideBlob, int]] = field(default_factory=list)

    def detect(self, image_bgr: np.ndarray, timestamp: float = 0.0) -> list[SideBlob]:
        """Return the moving blobs in this frame, highest first.

        A blob that stops moving is carried over for ``cfg.hold_frames`` frames
        with ``stale`` set, so a hand that stops at a height keeps the key it was
        holding. Carrying it per blob matters when both hands are in frame: the
        still top hand must not vanish just because the lower one is moving.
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

        self._held = self._carry_over(blobs)
        found = [blob for blob, _ in self._held]
        found.sort(key=lambda b: b.y)
        self._last = found[0] if found else None
        return found

    def _carry_over(self, blobs: list[SideBlob]) -> list[tuple[SideBlob, int]]:
        """Keep stopped blobs alive, one frame at a time.

        A held blob that a fresh blob overlaps is replaced by that fresh one: the
        movement was this hand, not a second one. Everything else ages, and a
        blob older than ``hold_frames`` is dropped so a hand that really left
        does release.
        """

        limit = max(0, int(self.cfg.hold_frames))
        kept: list[tuple[SideBlob, int]] = []
        for held, missing in self._held:
            if any(_overlaps(held, fresh) for fresh in blobs):
                continue
            missing += 1
            if missing <= limit:
                kept.append((_stale(held), missing))
        for fresh in blobs:
            kept.append((fresh, 0))
        return kept

    @property
    def last(self) -> SideBlob | None:
        return self._last

    def reset(self) -> None:
        self._previous = None
        self._last = None
        self._held.clear()

    def close(self) -> None:
        self.reset()


def _stale(blob: SideBlob) -> SideBlob:
    """A copy of ``blob`` marked as held over from an earlier frame."""

    return SideBlob(
        x=blob.x,
        y=blob.y,
        width=blob.width,
        height=blob.height,
        area=blob.area,
        stale=True,
    )


def _overlaps(first: SideBlob, second: SideBlob) -> bool:
    """True when two blobs cover mostly the same area of the frame."""

    ax0, ax1 = first.x - first.width / 2, first.x + first.width / 2
    ay0, ay1 = first.y - first.height / 2, first.y + first.height / 2
    bx0, bx1 = second.x - second.width / 2, second.x + second.width / 2
    by0, by1 = second.y - second.height / 2, second.y + second.height / 2
    overlap_w = min(ax1, bx1) - max(ax0, bx0)
    overlap_h = min(ay1, by1) - max(ay0, by0)
    if overlap_w <= 0 or overlap_h <= 0:
        return False
    overlap = overlap_w * overlap_h
    smaller = min(first.width * first.height, second.width * second.height)
    return smaller > 0 and overlap / smaller >= 0.3


def pick_blob(blobs: list[SideBlob]) -> SideBlob | None:
    """The blob that drives the input: the highest one.

    Two hands in front of a sideways camera produce two blobs. Only the higher
    one may hold a key, which is the same rule the front path uses, so a lower
    hand cannot double a note. Height decides first: a blob held over at the top
    keeps the key even while a lower blob is still moving, because otherwise the
    top note would drop the moment the other hand moved.
    """

    if not blobs:
        return None
    return min(blobs, key=lambda b: (b.y, b.stale))
