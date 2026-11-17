"""Small shared helpers."""

from __future__ import annotations

import contextlib
import os
import sys


@contextlib.contextmanager
def silenced_stderr(enabled: bool = True):
    """Temporarily point fd 2 at /dev/null.

    Used around native libraries that print banners on first use (MediaPipe's
    LiteRT runtime, OpenCV's bundled Qt). Python-level ``sys.stderr`` is left
    alone so tracebacks and our own messages still work.
    """

    if not enabled:
        yield
        return
    try:
        fd = os.dup(2)
    except OSError:
        yield
        return
    null = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 2)
        yield
    finally:
        os.dup2(fd, 2)
        os.close(null)
        os.close(fd)


def prefer_xcb_qt() -> None:
    """Make OpenCV's bundled Qt use X11/XWayland instead of a missing plugin.

    ``opencv-python`` ships only the ``xcb`` platform plugin. On a Wayland
    session with XWayland, ``DISPLAY`` is set and xcb works, but Qt still tries
    the wayland plugin first and logs a scary warning. Choosing xcb up front
    keeps the console clean. An explicit ``QT_QPA_PLATFORM`` always wins.
    """

    if os.environ.get("QT_QPA_PLATFORM"):
        return
    if os.environ.get("DISPLAY") and sys.platform.startswith("linux"):
        os.environ["QT_QPA_PLATFORM"] = "xcb"
