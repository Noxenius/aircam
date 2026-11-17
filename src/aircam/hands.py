"""Two-hand threshold gates, the dirtnithm-style control scheme.

Instead of splitting the image into six rows, each hand owns one key and that
key is held while the hand is *above* a horizontal line. This is the scheme
Dirtnithm uses: a left key and a right key, a threshold, a release delay, and an
optional mirror switch.

Like :mod:`aircam.mapper`, everything here is pure Python and time-injected so
it can be tested without a camera, a model or a keyboard.

Coordinate convention: ``y`` is the normalised vertical position of the hand in
the camera image, 0.0 at the top edge and 1.0 at the bottom edge, so "above the
line" means ``y < threshold``.
"""

from __future__ import annotations

from dataclasses import dataclass

IDLE = "idle"
PRESSED = "pressed"
RELEASING = "releasing"


@dataclass
class HandGate:
    """Holds one key while a hand stays above a threshold.

    The three states mirror Dirtnithm's ``HandStateService``:

    * **idle** - key up; crossing above the line presses it,
    * **pressed** - key down; dropping below the line starts a release delay,
    * **releasing** - key still down; coming back up cancels the release, and
      staying down past the delay releases the key.

    A hysteresis band around the threshold keeps a hand resting on the line from
    rattling the key, and ``min_dwell`` filters very short excursions on press.
    """

    threshold: float = 0.5
    hysteresis: float = 0.0
    release_delay: float = 0.0
    min_dwell: float = 0.0

    state: str = IDLE
    _releasing_since: float = 0.0
    _candidate_since: float = 0.0
    _candidate: bool = False

    def __post_init__(self) -> None:
        self.threshold = min(0.99, max(0.01, float(self.threshold)))
        self.hysteresis = min(0.49, max(0.0, float(self.hysteresis)))
        self.release_delay = max(0.0, float(self.release_delay))
        self.min_dwell = max(0.0, float(self.min_dwell))

    # -- geometry ---------------------------------------------------------

    @property
    def press_line(self) -> float:
        return self.threshold - self.hysteresis

    @property
    def release_line(self) -> float:
        return self.threshold + self.hysteresis

    def above(self, y: float | None) -> bool:
        """True when a hand is clearly above the press line."""

        return y is not None and y <= self.press_line

    def below(self, y: float | None) -> bool:
        """True when a hand is clearly below the release line (or gone)."""

        return y is None or y >= self.release_line

    @property
    def pressed(self) -> bool:
        return self.state in {PRESSED, RELEASING}

    # -- state machine ----------------------------------------------------

    def update(self, y: float | None, now: float) -> bool:
        """Feed one hand position and return whether the key should be held."""

        if self.state == IDLE:
            self._handle_idle(y, now)
        elif self.state == PRESSED:
            self._handle_pressed(y, now)
        else:
            self._handle_releasing(y, now)
        return self.pressed

    def _handle_idle(self, y: float | None, now: float) -> None:
        if not self.above(y):
            self._candidate = False
            return
        if self.min_dwell <= 0.0:
            self.state = PRESSED
            return
        if not self._candidate:
            self._candidate = True
            self._candidate_since = now
        if now - self._candidate_since >= self.min_dwell:
            self.state = PRESSED
            self._candidate = False

    def _handle_pressed(self, y: float | None, now: float) -> None:
        if not self.below(y):
            return
        self._releasing_since = now
        if self.release_delay <= 0.0:
            self.state = IDLE
            self._candidate = False
            return
        self.state = RELEASING

    def _handle_releasing(self, y: float | None, now: float) -> None:
        if self.above(y):
            self.state = PRESSED
            self._candidate = False
            return
        if now - self._releasing_since >= self.release_delay:
            self.state = IDLE
            self._candidate = False

    def reset(self) -> None:
        self.state = IDLE
        self._releasing_since = 0.0
        self._candidate_since = 0.0
        self._candidate = False


@dataclass
class HandGates:
    """The left/right pair plus the zone indexes the engine keys off."""

    left: HandGate
    right: HandGate

    def update(self, left_y: float | None, right_y: float | None,
               now: float) -> set[int]:
        zones: set[int] = set()
        if self.left.update(left_y, now):
            zones.add(0)
        if self.right.update(right_y, now):
            zones.add(1)
        return zones

    def reset(self) -> None:
        self.left.reset()
        self.right.reset()

    def gate(self, index: int) -> HandGate:
        return self.left if index == 0 else self.right


def build_gates(zones) -> "HandGates":
    """Build the left/right pair from a :class:`aircam.config.ZoneConfig`."""

    common = dict(
        threshold=zones.threshold,
        hysteresis=zones.hysteresis,
        release_delay=zones.release_delay,
        min_dwell=zones.min_dwell,
    )
    return HandGates(HandGate(**common), HandGate(**common))


def split_hands(hands: list) -> tuple[object | None, object | None]:
    """Pick the left and right hand from a tracker result.

    MediaPipe's handedness label is relative to the *camera*, so with a mirrored
    image (or a camera behind the player) it can be flipped. When the labels are
    missing or duplicated we fall back to image order, which is stable for a
    camera that sees both hands side by side.
    """

    left = None
    right = None
    for hand in hands:
        if hand.label == "left" and left is None:
            left = hand
        elif hand.label == "right" and right is None:
            right = hand
    if left is not None or right is not None:
        return left, right
    ordered = sorted(hands, key=lambda h: h.palm_x)
    if len(ordered) >= 2:
        return ordered[0], ordered[1]
    if len(ordered) == 1:
        # A single hand cannot be assigned a side reliably; let the caller
        # decide by passing it as the left hand, which is the common case for a
        # right-handed player reaching across.
        return ordered[0], None
    return None, None
