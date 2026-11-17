"""Hand height to air zone logic.

Everything in here is pure Python and time-injected, so the whole behaviour can
be unit tested without a camera, a model or a keyboard.

Coordinate convention: ``y`` is the normalised vertical position of the hand in
the camera image, 0.0 at the top edge and 1.0 at the bottom edge. Zone 0 is the
topmost air row, which is what Brokenithm sends as air zone 4.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ZoneMapper:
    """Maps a hand height to a held air zone with debouncing.

    The mapper owns three pieces of behaviour that keep the keyboard output
    usable:

    * **hysteresis** - a zone change needs the hand to be clearly past the
      boundary, so a hand hovering on a line does not rattle between rows,
    * **min_dwell** - a new zone must stay the candidate for a moment before it
      is accepted, which filters jitter and fast passes,
    * **release delay** - a zone that was just left stays held for a few more
      milliseconds, so a quick flick still produces one clean press/release
      instead of being dropped.
    """

    count: int = 6
    top: float = 0.06
    bottom: float = 0.94
    # Strip at the bottom of the band with no tiles at all. A hand there holds
    # nothing instead of being pinned to the last row, so lowering the hand out
    # of the play area releases the key.
    dead_zone: float = 0.06
    # Latency-first defaults: a zone change is applied on the frame it is seen.
    # Hysteresis, dwell and release delay are opt-in knobs for a steadier but
    # slower feel, not something the input path pays for by default.
    hysteresis: float = 0.0
    release_delay: float = 0.0
    min_dwell: float = 0.0
    lost_grace: float = 0.12
    # A hand that stops in the air keeps its zone. Resting at a height is a
    # normal way to hold a note, and the landmark model drops a still hand, so
    # stillness must never release the key on its own. ``0`` means hold
    # indefinitely; a positive value releases after that many seconds.
    hold: float = 0.0
    simple: bool = False
    # A hand above the top row still belongs to the first row: reaching past the
    # band must not drop the key. The bottom is handled by ``dead_zone``.
    clamp: bool = True

    zone: int | None = None
    _candidate: int | None = None
    _candidate_since: float = 0.0
    _last_seen: float | None = None
    _deadlines: dict[int, float] = field(default_factory=dict)
    _pressed: set[int] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.count = max(1, int(self.count))
        if not 0.0 <= self.top < self.bottom <= 1.0:
            raise ValueError("zone band must satisfy 0 <= top < bottom <= 1")
        # The tiles have to keep some height, so the dead zone cannot eat the
        # whole band.
        self.dead_zone = min(
            max(0.0, float(self.dead_zone)), max(0.0, self.bottom - self.top - 0.05)
        )
        self.hysteresis = min(0.49, max(0.0, float(self.hysteresis)))
        self.release_delay = max(0.0, float(self.release_delay))
        self.min_dwell = max(0.0, float(self.min_dwell))
        self.lost_grace = max(0.0, float(self.lost_grace))

    # -- geometry ---------------------------------------------------------

    @property
    def tiles_bottom(self) -> float:
        """Bottom edge of the last tile; below it is the dead zone."""

        return self.bottom - self.dead_zone

    def position(self, y: float) -> float | None:
        """Continuous zone coordinate, 0.0 at the top of zone 0.

        With ``clamp`` on (the default) a hand above the band is pinned to the
        first row instead of being reported as out of range: reaching past the
        top row is a normal air gesture, and dropping the key there reads as the
        input pausing itself. Below the last tile there is a dead zone with no
        tiles, and a hand there holds nothing.
        """

        if y > self.tiles_bottom:
            return None
        if y < self.top:
            if not self.clamp:
                return None
            y = self.top
        span = self.tiles_bottom - self.top
        return (y - self.top) / span * self.count

    def raw_zone(self, y: float) -> int | None:
        """Zone for a y position, ignoring hysteresis and timing."""

        pos = self.position(y)
        if pos is None:
            return None
        # The epsilon keeps exact boundaries (e.g. 0.5 in a 0.2..0.8 band) in
        # the lower zone instead of losing them to float rounding.
        return min(self.count - 1, max(0, int(pos + 1e-9)))

    def zone_bounds(self, index: int) -> tuple[float, float]:
        """Image-space ``(top, bottom)`` of one zone."""

        span = (self.tiles_bottom - self.top) / self.count
        start = self.top + index * span
        return start, start + span

    def _apply_hysteresis(self, raw: int | None, y: float | None) -> int | None:
        current = self.zone
        if raw is None or current is None or raw == current:
            return raw
        pos = self.position(y) if y is not None else None
        if pos is None:
            return raw
        margin = self.hysteresis * self.count
        # Sticky band around the current zone: [current - margin, current + 1 + margin]
        if current - margin <= pos <= current + 1 + margin:
            return current
        return raw

    # -- state machine ----------------------------------------------------

    def update(self, y: float | None, now: float) -> set[int]:
        """Feed one hand position and return the zones that should be held."""

        if y is not None:
            self._last_seen = now

        if y is None and self._last_seen is not None:
            # A hand that stops in the air keeps its key: the detector drops a
            # still hand, so silence is not the same as leaving. ``hold == 0``
            # holds indefinitely, and only a new position, the dead zone, pause
            # or a reset releases it. A positive ``hold`` releases after that
            # many seconds instead.
            if self.hold > 0.0 and (now - self._last_seen) > max(
                self.lost_grace, self.hold
            ):
                self.zone = None
                self._candidate = None

        raw = self.raw_zone(y) if y is not None else None
        if raw is not None and self.simple:
            raw = 0

        if y is None and self.zone is not None:
            # Still inside the grace window: keep the current zone held.
            target = self.zone
        else:
            target = self._apply_hysteresis(raw, y)

        if target is None:
            self.zone = None
            self._candidate = None
        elif target == self.zone:
            self._candidate = None
            self._deadlines[target] = now + self.release_delay
        elif self.zone is None:
            # First acquisition is instant, so a raised hand presses at once.
            self.zone = target
            self._candidate = None
            self._deadlines[target] = now + self.release_delay
        else:
            if target != self._candidate:
                self._candidate = target
                self._candidate_since = now
            if now - self._candidate_since >= self.min_dwell:
                self.zone = target
                self._candidate = None
                self._deadlines[target] = now + self.release_delay

        # Only one row is ever held. A release delay must not keep a lower row
        # down while the hand is already in a higher one: that reads as two notes
        # at once, and holding a top tile has to ignore the tiles below it. The
        # delay therefore only applies once the hand has left the band entirely.
        active: set[int] = set()
        if self.zone is not None:
            active.add(self.zone)
        else:
            for index, deadline in self._deadlines.items():
                if now < deadline:
                    active.add(index)

        for index in list(self._deadlines):
            if index not in active:
                del self._deadlines[index]

        self._pressed = active
        return set(active)

    @property
    def pressed(self) -> set[int]:
        return set(self._pressed)

    def reset(self) -> None:
        self.zone = None
        self._candidate = None
        self._candidate_since = 0.0
        self._last_seen = None
        self._deadlines.clear()
        self._pressed.clear()


def diff_keys(previous: set[int], current: set[int]) -> tuple[set[int], set[int]]:
    """Return ``(newly_pressed, newly_released)``."""

    return current - previous, previous - current
