"""Preview window drawing.

The overlay is deliberately loud: the zone band (or the two-hand threshold
line), the live zone highlight, the held keys and the hand position all have to
be readable from a glance while playing, not just while setting up.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .mapper import ZoneMapper
from .tracker import CONNECTIONS, Hand
from .util import silenced_stderr

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (245, 245, 245)
GREY = (140, 140, 140)
DIM = (70, 70, 70)
GREEN = (90, 220, 120)
RED = (90, 90, 235)
YELLOW = (80, 210, 250)
CYAN = (230, 200, 90)
ORANGE = (60, 140, 250)


@dataclass
class OverlayState:
    fps: float = 0.0
    inference_ms: float = 0.0
    hand: Hand | None = None
    hands: tuple[Hand, ...] = ()
    zone: int | None = None
    held: tuple[int, ...] = ()
    key_labels: tuple[str, ...] = ()
    # Bottom-left line. Only calibration and skeleton notices go here, so the
    # corner stays empty during play instead of reporting every state change.
    notice: str = ""
    error: str = ""
    paused: bool = False
    backend: str = ""
    mode: str = "rows"
    thresholds: tuple[float, float] = (0.5, 0.5)
    # Which tab is showing: "front" (hand landmarks) or "side" (movement).
    tab: str = "front"
    tabs: tuple[str, ...] = ("front", "side")
    # Moving blobs on the side tab, highest first.
    blobs: tuple = ()


def _text(img: np.ndarray, text: str, org: tuple[int, int], scale: float = 0.55,
          color: tuple[int, int, int] = WHITE, thickness: int = 1) -> None:
    cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def _fit(text: str, max_width: int, scale: float) -> str:
    """Shorten text with an ellipsis so it never runs under another overlay."""

    if max_width <= 0:
        return ""
    if cv2.getTextSize(text, FONT, scale, 1)[0][0] <= max_width:
        return text
    trimmed = text
    while trimmed and cv2.getTextSize(trimmed + "...", FONT, scale, 1)[0][0] > max_width:
        trimmed = trimmed[:-1]
    return (trimmed + "...") if trimmed else ""


def draw_zones(img: np.ndarray, mapper: ZoneMapper, held: set[int],
               labels: list[str]) -> None:
    """Draw one tile per key and light it up when the hand line is inside it.

    The tiles are the keybinds: the horizontal hand line crossing a tile is
    exactly the moment that key is pressed, so the preview shows the input
    decision rather than a decorative band.
    """

    height, width = img.shape[:2]
    band_top = int(mapper.top * height)
    band_bottom = int(mapper.bottom * height)
    tiles_bottom = int(mapper.tiles_bottom * height)
    tile_w = max(72, min(150, width // 4))
    tile_x0 = max(0, width - tile_w - 6)
    for index in range(mapper.count):
        start, stop = mapper.zone_bounds(index)
        y0, y1 = int(start * height), int(stop * height)
        active = index in held
        colour = GREEN if active else GREY
        if active:
            overlay = img.copy()
            cv2.rectangle(overlay, (0, y0), (width, y1), (40, 90, 40), -1)
            cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)
        cv2.line(img, (0, y0), (width, y0), colour, 2 if active else 1)
        label = labels[index] if index < len(labels) else "?"
        chip = f"{index + 1}  [{label}]"
        # Shrink the chip on small frames so six tiles still fit their rows.
        scale = 0.5
        (tw, th), base = cv2.getTextSize(chip, FONT, scale, 1)
        chip_h = th + base + 8
        if chip_h > (y1 - y0) - 2:
            scale = 0.38
            (tw, th), base = cv2.getTextSize(chip, FONT, scale, 1)
            chip_h = th + base + 4
        # Centre the chip in its tile so the tile itself reads as the key. The
        # chip may not spill out of the frame, but it must not be pushed up into
        # the tile above either: that made the lower rows look like they were
        # missing or out of range.
        y_top = y0 + max(0, (y1 - y0 - chip_h) // 2)
        y_top = max(0, min(y_top, height - chip_h))
        fill = (35, 110, 45) if active else (25, 25, 25)
        cv2.rectangle(img, (tile_x0, y_top), (width - 4, y_top + chip_h), fill, -1)
        cv2.rectangle(img, (tile_x0, y_top), (width - 4, y_top + chip_h),
                      colour, 2 if active else 1)
        _text(img, chip, (tile_x0 + 5, y_top + th + 4), scale,
              WHITE if active else colour, 2 if active else 1)
    if tiles_bottom < band_bottom:
        # The dead zone has no tiles: shade it so it reads as "nothing here"
        # rather than as a row that is somehow missing.
        overlay = img.copy()
        cv2.rectangle(overlay, (0, tiles_bottom), (width, band_bottom),
                      (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
        step = max(10, width // 24)
        for x in range(-height, width, step):
            cv2.line(img, (x, tiles_bottom), (x + (band_bottom - tiles_bottom),
                                             band_bottom), DIM, 1)
        cv2.line(img, (0, tiles_bottom), (width, tiles_bottom), GREY, 1)
    cv2.line(img, (0, band_bottom), (width, band_bottom), GREY, 1)
    # Outline the whole band once so the play area is obvious.
    cv2.rectangle(img, (1, band_top), (width - 2, band_bottom), DIM, 1)


def draw_thresholds(img: np.ndarray, thresholds: tuple[float, float],
                    held: set[int], labels: list[str]) -> None:
    """Draw the two-hand press lines plus one tile per keybind.

    The tile lights up the moment the hand line crosses it, so the preview shows
    the same decision the keyboard gets.
    """

    height, width = img.shape[:2]
    half = width // 2
    for index, threshold in enumerate(thresholds):
        y = int(threshold * height)
        active = index in held
        colour = GREEN if active else GREY
        x0, x1 = (0, half) if index == 0 else (half, width)
        cv2.line(img, (x0, y), (x1, y), colour, 2 if active else 1)
        label = labels[index] if index < len(labels) else "?"
        chip = f"{label}"
        scale = 0.5 if width >= 480 else 0.38
        (tw, th), base = cv2.getTextSize(chip, FONT, scale, 1)
        chip_h = th + base + 8
        chip_w = tw + 14
        tx0 = 4 if index == 0 else half + 4
        ty0 = max(0, min(y - chip_h - 3, height - 50 - chip_h))
        fill = (35, 110, 45) if active else (25, 25, 25)
        cv2.rectangle(img, (tx0, ty0), (tx0 + chip_w, ty0 + chip_h), fill, -1)
        cv2.rectangle(img, (tx0, ty0), (tx0 + chip_w, ty0 + chip_h),
                      colour, 2 if active else 1)
        _text(img, chip, (tx0 + 6, ty0 + th + 4), scale,
              WHITE if active else colour, 2 if active else 1)
    cv2.line(img, (half, 0), (half, height), DIM, 1)


def draw_hand(img: np.ndarray, hand: Hand, show_skeleton: bool = True,
              colour: tuple[int, int, int] = YELLOW) -> None:
    height, width = img.shape[:2]
    points = [(int(x * width), int(y * height)) for x, y in hand.landmarks]
    # A hand held over from an earlier frame, or one too small to trust for
    # input, is still a hand: draw it dimmed rather than hiding it.
    thickness = 1 if hand.stale or hand.weak else 2
    if show_skeleton:
        for a, b in CONNECTIONS:
            if a < len(points) and b < len(points):
                cv2.line(img, points[a], points[b], CYAN, 1, cv2.LINE_AA)
        for point in points:
            cv2.circle(img, point, 3, WHITE, -1, cv2.LINE_AA)
    palm = (int(hand.palm_x * width), int(hand.palm_y * height))
    cv2.circle(img, palm, 9, colour, thickness, cv2.LINE_AA)
    cv2.line(img, (0, palm[1]), (width, palm[1]), colour, 1, cv2.LINE_AA)
    if hand.stale or hand.weak:
        cv2.circle(img, palm, 13, colour, 1, cv2.LINE_AA)


def draw_tabs(img: np.ndarray, tabs: tuple[str, ...], active: str,
              labels: dict[str, str] | None = None) -> int:
    """Draw the tab strip along the top and return its bottom edge in pixels.

    The strip is drawn before the HUD so the HUD can start below it instead of
    covering the active tab.
    """

    height, width = img.shape[:2]
    labels = labels or {}
    scale = 0.5 if width >= 480 else 0.36
    pad = 4
    x = pad
    bottom = pad
    for name in tabs:
        text = labels.get(name, name)
        (tw, th), base = cv2.getTextSize(text, FONT, scale, 1)
        chip_w = tw + 14
        chip_h = th + base + 8
        chip_y = pad
        on = name == active
        fill = (45, 120, 55) if on else (25, 25, 25)
        colour = GREEN if on else GREY
        cv2.rectangle(img, (x, chip_y), (x + chip_w, chip_y + chip_h), fill, -1)
        cv2.rectangle(img, (x, chip_y), (x + chip_w, chip_y + chip_h),
                      colour, 2 if on else 1)
        _text(img, text, (x + 6, chip_y + th + 4), scale,
              WHITE if on else colour, 1)
        x += chip_w + pad
        bottom = max(bottom, chip_y + chip_h)
    return bottom


def draw_blobs(img: np.ndarray, blobs: tuple, driving=None) -> None:
    """Mark every moving blob, with the one driving the key highlighted."""

    height, width = img.shape[:2]
    for blob in blobs:
        x0 = int((blob.x - blob.width / 2.0) * width)
        y0 = int((blob.y - blob.height / 2.0) * height)
        x1 = int((blob.x + blob.width / 2.0) * width)
        y1 = int((blob.y + blob.height / 2.0) * height)
        is_driving = driving is not None and blob is driving
        colour = YELLOW if is_driving else ORANGE
        thickness = 1 if blob.stale else 2
        cv2.rectangle(img, (x0, y0), (x1, y1), colour, thickness, cv2.LINE_AA)
        centre = (int(blob.x * width), int(blob.y * height))
        cv2.circle(img, centre, 6, colour, thickness, cv2.LINE_AA)
        cv2.line(img, (0, centre[1]), (width, centre[1]), colour, 1, cv2.LINE_AA)
        if blob.stale:
            cv2.circle(img, centre, 10, colour, 1, cv2.LINE_AA)


def hud_box(state: OverlayState, top: int, width: int) -> tuple[int, int, int, int]:
    """The HUD rectangle as ``(x0, y0, x1, y1)``, independent of its contents.

    The box is sized for the tallest line count the current tab can reach, so it
    keeps one size and one position instead of growing and shrinking per frame,
    and it starts a gap below the tab strip rather than touching it.
    """

    scale = 0.5 if width >= 480 else 0.36
    line_h = max(11, int(round(20 * scale / 0.5)))
    pad = max(4, int(round(10 * scale / 0.5)))
    capacity = 4 if state.tab == "side" else 5
    y0 = max(0, int(top)) + pad
    box_h = pad * 2 + line_h * capacity
    box_w = min(width - 2, max(120, int(round(250 * scale / 0.5))))
    return 0, y0, box_w, y0 + box_h


def draw_hud(img: np.ndarray, state: OverlayState, top: int = 0) -> None:
    height, width = img.shape[:2]
    # The default capture is 320x240, so the HUD has to fit a small frame
    # without covering the key tiles.
    scale = 0.5 if width >= 480 else 0.36
    line_h = max(11, int(round(20 * scale / 0.5)))
    pad = max(4, int(round(10 * scale / 0.5)))
    # Leave a gap below the tab strip so the two never read as one block.
    _, top, box_w, box_bottom = hud_box(state, top, width)
    lines = [
        f"{state.fps:5.1f} fps  {state.inference_ms:4.1f} ms  {state.mode}",
        f"backend: {state.backend}" + ("  PAUSED" if state.paused else ""),
    ]
    if state.tab == "side":
        if state.blobs:
            heights = " ".join(
                f"{b.y:.2f}" + ("*" if b.stale else "") for b in state.blobs[:3]
            )
            lines.append("move: " + heights)
        else:
            lines.append("no movement")
    elif state.mode == "hands":
        if state.hands:
            sides = []
            for hand in state.hands:
                sides.append(f"{hand.label[0]}={hand.palm_y:.2f}")
            lines.append("hands: " + " ".join(sides))
        else:
            lines.append("no hands")
        lines.append(
            f"lines: {state.thresholds[0]:.2f} / {state.thresholds[1]:.2f}"
        )
    elif state.zone is not None:
        label = state.key_labels[state.zone] if state.zone < len(state.key_labels) else "?"
        lines.append(f"zone {state.zone + 1}/{len(state.key_labels)} [{label}]")
        if len(state.hands) > 1:
            sides = [
                f"{h.label[0]}={h.palm_y:.2f}" + ("*" if h.stale else "")
                for h in state.hands
            ]
            lines.append("hands: " + " ".join(sides))
    elif state.hands:
        # The hand is not driving a zone yet, but it is still on screen (or
        # being guessed at), so say where it is rather than "no hand".
        sides = [
            f"{h.label[0]}={h.palm_y:.2f}" + ("*" if h.stale else "")
            for h in state.hands
        ]
        lines.append("hands: " + " ".join(sides))
    else:
        lines.append("no hand")
    if state.held:
        keys = ", ".join(
            state.key_labels[i] for i in state.held if i < len(state.key_labels)
        )
        lines.append(f"held: {keys}")

    overlay = img.copy()
    cv2.rectangle(overlay, (0, top), (box_w, box_bottom), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.62, img, 0.38, 0, img)
    for i, line in enumerate(lines):
        colour = RED if state.paused else WHITE
        _text(img, line, (pad, top + pad + line_h - 4 + i * line_h), scale, colour, 1)

    legend = "/ pause  . tab  ' calibrate  ; skeleton  \\ quit"
    if state.mode == "hands":
        legend = "/ pause  . tab  ' calibrate  ; skeleton  m mirror  \\ quit"
    legend_scale = 0.45 if width >= 480 else 0.32
    (tw, th), base = cv2.getTextSize(legend, FONT, legend_scale, 1)
    lx = max(pad, width - tw - pad)
    ly = height - max(6, int(round(14 * legend_scale / 0.45)))
    # Keep the notice clear of the legend chip on the right.
    status_room = max(80, lx - pad - 12)
    if state.error:
        _text(img, _fit(state.error, status_room, scale), (pad, ly - line_h), scale, RED, 2)
    elif state.notice:
        _text(img, _fit(state.notice, status_room, scale), (pad, ly - line_h), scale, GREY, 1)
    overlay = img.copy()
    cv2.rectangle(
        overlay,
        (lx - 4, ly - th - 3),
        (lx + tw + 4, ly + base + 2),
        (18, 18, 18),
        -1,
    )
    cv2.addWeighted(overlay, 0.62, img, 0.38, 0, img)
    _text(img, legend, (lx, ly), legend_scale, GREY, 1)


def render(frame_bgr: np.ndarray, mapper: ZoneMapper, state: OverlayState,
           labels: list[str], show_skeleton: bool = True,
           mode: str = "rows", tab: str | None = None) -> np.ndarray:
    img = frame_bgr.copy()
    held = set(state.held)
    active_tab = state.tab if tab is None else tab
    strip = 0
    if state.tabs:
        strip = draw_tabs(
            img, state.tabs, active_tab,
            {"front": "front", "side": "side"},
        )
    if active_tab == "side":
        # The side tab never draws hands: it has no landmarks to draw, and the
        # front path must stay untouched.
        draw_zones(img, mapper, held, labels)
        driving = state.blobs[0] if state.blobs else None
        draw_blobs(img, state.blobs, driving)
    elif mode == "hands":
        draw_thresholds(img, state.thresholds, held, labels)
        for index, hand in enumerate(state.hands):
            colour = ORANGE if index == 0 else CYAN
            draw_hand(img, hand, show_skeleton, colour)
    else:
        draw_zones(img, mapper, held, labels)
        # Every detected hand is drawn, not just the one driving the zones, so
        # a second hand or an unreliable landmark set is still visible.
        for hand in state.hands or ((state.hand,) if state.hand else ()):
            driving = state.hand is not None and hand is state.hand
            draw_hand(img, hand, show_skeleton, YELLOW if driving else ORANGE)
    draw_hud(img, state, top=strip)
    return img


@dataclass
class PreviewResult:
    open: bool
    key: str | None = None


class Preview:
    """Thin wrapper over a resizable OpenCV window."""

    def __init__(self, title: str = "aircam", scale: float = 1.0) -> None:
        self.title = title
        self.scale = max(0.25, min(2.0, scale))
        self._open = False

    def show(self, image: np.ndarray) -> PreviewResult:
        """Display a frame and report window state plus any key press."""

        if self.scale != 1.0:
            image = cv2.resize(
                image, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA
            )
        if not self._open:
            with silenced_stderr():
                # WINDOW_GUI_NORMAL drops the Qt toolbar (the pan/zoom/save
                # buttons along the top) and its status bar, leaving just the
                # image. The window is still resizable.
                cv2.namedWindow(
                    self.title, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL
                )
            self._open = True
        cv2.imshow(self.title, image)
        return self._poll()

    def poll(self) -> PreviewResult:
        """Pump the GUI event loop without redrawing the last frame."""

        if not self._open:
            return PreviewResult(open=True, key=None)
        return self._poll()

    def _poll(self) -> PreviewResult:
        raw = cv2.waitKey(1) & 0xFF
        key = chr(raw) if 32 <= raw < 127 else None
        if raw == 27:
            key = "esc"
        if cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
            return PreviewResult(open=False, key=key)
        return PreviewResult(open=True, key=key)

    def close(self) -> None:
        if self._open:
            cv2.destroyWindow(self.title)
            self._open = False
