"""Camera capture.

Wraps ``cv2.VideoCapture`` so a webcam, a video file and a looping demo clip
behave the same way. Also exposes the capture properties the CLI wants to print
and a ``synthetic`` source for machines without a camera.

Latency matters more than frame completeness here: for a live device the capture
runs on a background thread that keeps only the newest frame, so the tracking
loop never works through a backlog of stale frames after a slow inference step.
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from .config import CameraConfig
from .util import silenced_stderr


class CameraError(RuntimeError):
    """Raised when the camera cannot be opened or yields no frames."""


@dataclass
class Frame:
    image: np.ndarray
    index: int
    timestamp: float
    width: int
    height: int


def _is_file_source(source: str) -> bool:
    return bool(source) and Path(source).is_file()


class Camera:
    def __init__(self, cfg: CameraConfig) -> None:
        self.cfg = cfg
        self.cap: cv2.VideoCapture | None = None
        self.source_desc = ""
        self._synthetic = cfg.source == "synthetic"
        self._is_file = False
        self._frame_index = 0
        self._last_ts = 0.0
        self._pending: np.ndarray | None = None
        self._thread: threading.Thread | None = None
        self._running = False
        self._cond = threading.Condition()
        self._latest: Frame | None = None
        self._consumed = 0
        self._grab_error = ""

    @property
    def reconnectable(self) -> bool:
        """True when a dropped stream can be reopened (a live device, not a file)."""

        return not self._synthetic and not self._is_file

    @property
    def threaded(self) -> bool:
        """True when frames are grabbed on a background thread."""

        return bool(self.cfg.threaded) and self.reconnectable

    # -- lifecycle --------------------------------------------------------

    def open(self) -> "Camera":
        if self._synthetic:
            self.source_desc = "synthetic"
            return self
        # OpenCV logs a multi-line FFMPEG/obsensor trace for a bad index; the
        # CLI prints one clean error instead.
        try:
            cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
        except (AttributeError, cv2.error):
            pass
        if self.cfg.source:
            target: int | str = self.cfg.source
            self._is_file = _is_file_source(self.cfg.source)
            self.source_desc = self.cfg.source
        else:
            target = self.cfg.index
            self.source_desc = f"/dev/video{self.cfg.index}"
        with silenced_stderr():
            cap = self._open_capture(target)
            opened = cap.isOpened()
        if not opened:
            cap.release()
            raise CameraError(
                f"cannot open {self.source_desc}. Check 'v4l2-ctl --list-devices' "
                "and that your user can read the device."
            )
        if not self._is_file:
            self._configure(cap)
        self.cap = cap
        ok, probe = cap.read()
        if not ok:
            raise CameraError(f"{self.source_desc} opened but returned no frames")
        if self.threaded:
            self._start_grabber()
            if not self._wait_first_frame():
                raise CameraError(
                    f"{self.source_desc} opened but the capture thread produced no frames"
                )
        else:
            self._pending = probe
        return self

    def _wait_first_frame(self, timeout: float = 2.0) -> bool:
        """Block until the grabber has one frame ready.

        ``open()`` returning before the first frame would make the very first
        ``read()`` look like a dead stream and trigger a pointless reconnect.
        """

        deadline = time.monotonic() + timeout
        with self._cond:
            while self._latest is None and not self._grab_error:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(remaining)
            return self._latest is not None

    def _open_capture(self, target: int | str) -> cv2.VideoCapture:
        # V4L2 talks to the device directly; the default backend can route
        # through FFMPEG/GStreamer and add buffering latency.
        if isinstance(target, int) and sys.platform.startswith("linux"):
            cap = cv2.VideoCapture(target, cv2.CAP_V4L2)
            if cap.isOpened():
                return cap
            cap.release()
        return cv2.VideoCapture(target)

    def _configure(self, cap: cv2.VideoCapture) -> None:
        # FourCC first: many webcams only expose 60 fps at 720p through MJPG.
        fourcc = (self.cfg.fourcc or "").strip()
        if fourcc:
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc[:4].ljust(4)))
            except cv2.error:
                pass
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.height)
        cap.set(cv2.CAP_PROP_FPS, self.cfg.fps)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, max(1, int(self.cfg.buffer_size)))
        except cv2.error:
            pass

    def _start_grabber(self) -> None:
        self._running = True
        self._grab_error = ""
        self._thread = threading.Thread(
            target=self._grab_loop, name="aircam-capture", daemon=True
        )
        self._thread.start()

    def _grab_loop(self) -> None:
        assert self.cap is not None
        while self._running:
            ok, image = self.cap.read()
            if not ok:
                with self._cond:
                    self._grab_error = "stream ended"
                    self._cond.notify_all()
                return
            if self.cfg.flip_vertical:
                image = cv2.flip(image, 0)
            height, width = image.shape[:2]
            now = time.monotonic()
            with self._cond:
                if not self._running:
                    return
                ts = max(now, self._last_ts + 1e-4)
                self._last_ts = ts
                self._latest = Frame(image, self._frame_index, ts, width, height)
                self._frame_index += 1
                self._cond.notify_all()

    # -- reading ----------------------------------------------------------

    def read(self) -> Frame | None:
        if self._synthetic:
            return self._synthetic_frame()
        if self.threaded:
            return self._read_threaded()
        assert self.cap is not None
        if self._pending is not None:
            image = self._pending
            self._pending = None
            ok = True
        else:
            ok, image = self.cap.read()
        if not ok:
            if self._is_file and self.cfg.loop_file:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, image = self.cap.read()
            if not ok:
                return None
        if self.cfg.flip_vertical:
            image = cv2.flip(image, 0)
        height, width = image.shape[:2]
        now = time.monotonic()
        # Keep timestamps monotonic even for files played faster than real time.
        ts = max(now, self._last_ts + 1e-4)
        self._last_ts = ts
        frame = Frame(image, self._frame_index, ts, width, height)
        self._frame_index += 1
        return frame

    def _read_threaded(self) -> Frame | None:
        # A frame can be late by a few frame intervals without the stream being
        # dead, so allow generous slack before deciding anything.
        timeout = max(0.25, 4.0 / max(1, self.cfg.fps))
        deadline = time.monotonic() + timeout
        with self._cond:
            while self._running and not self._grab_error and (
                self._latest is None or self._latest.index < self._consumed
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(remaining)
            frame = self._latest
            if frame is None:
                return None
            if frame.index >= self._consumed:
                self._consumed = frame.index + 1
                return frame
            if self._grab_error:
                # The grabber died and nothing new arrived: let the caller
                # reconnect instead of spinning on a stale frame.
                return None
            # Slow frame, not a dead stream: reuse the newest frame so the
            # tracking loop keeps running and the preview stays responsive.
            self._consumed = frame.index + 1
            return frame

    def frames(self) -> Iterator[Frame]:
        while True:
            frame = self.read()
            if frame is None:
                return
            yield frame

    def properties(self) -> dict[str, float]:
        if self.cap is None:
            return {}
        props = {
            "width": cv2.CAP_PROP_FRAME_WIDTH,
            "height": cv2.CAP_PROP_FRAME_HEIGHT,
            "fps": cv2.CAP_PROP_FPS,
            "fourcc": cv2.CAP_PROP_FOURCC,
        }
        out: dict[str, float] = {}
        for name, prop in props.items():
            try:
                out[name] = self.cap.get(prop)
            except cv2.error:
                continue
        fourcc = int(out.pop("fourcc", 0))
        if fourcc:
            out["fourcc"] = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4))
        return out

    def _synthetic_frame(self) -> Frame:
        width, height = self.cfg.width, self.cfg.height
        # Pace first, then stamp: the timestamp must mark when the frame became
        # available, otherwise latency measurements include the sleep.
        time.sleep(1.0 / max(1, self.cfg.fps))
        image = np.full((height, width, 3), 24, np.uint8)
        t = self._frame_index / max(1, self.cfg.fps)
        y = int(height * (0.5 + 0.42 * np.sin(t * 1.5)))
        cv2.circle(image, (width // 2, y), max(12, height // 14), (200, 200, 200), -1)
        cv2.putText(
            image,
            "synthetic",
            (16, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (120, 120, 120),
            1,
            cv2.LINE_AA,
        )
        now = time.monotonic()
        ts = max(now, self._last_ts + 1e-4)
        self._last_ts = ts
        frame = Frame(image, self._frame_index, ts, width, height)
        self._frame_index += 1
        return frame

    def close(self) -> None:
        self._running = False
        with self._cond:
            self._cond.notify_all()
        thread = self._thread
        self._thread = None
        if thread is not None:
            thread.join(timeout=1.0)
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        with self._cond:
            self._latest = None
            self._consumed = 0
            self._grab_error = ""

    def __enter__(self) -> "Camera":
        return self.open()

    def __exit__(self, *exc: object) -> None:
        self.close()
