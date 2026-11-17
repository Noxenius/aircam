"""Keyboard output backends.

Three backends are available:

``uinput``
    Creates a real virtual keyboard through ``/dev/uinput``. This is the
    default: it needs no daemon, works on X11 and Wayland, and is seen by games
    as an ordinary keyboard. Requires write access to ``/dev/uinput``.

``ydotool``
    Shells out to ``ydotool key``. Works when ``/dev/uinput`` is not reachable
    from the current user but a ``ydotoold`` daemon is running.

``dry-run``
    Logs presses instead of sending them, for testing the tracker.
"""

from __future__ import annotations

import fcntl
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path

from . import keymap

# linux/uinput.h
UINPUT_MAX_NAME_SIZE = 80
UI_DEV_SETUP = 0x405C5503
UI_DEV_CREATE = 0x5501
UI_DEV_DESTROY = 0x5502
UI_SET_EVBIT = 0x40045564
UI_SET_KEYBIT = 0x40045565
UI_SET_PHYS = 0x4004556C
EV_SYN = 0x00
EV_KEY = 0x01
SYN_REPORT = 0

ABS_MAX = 0x3F
KEY_MAX = 0x2FF

# KEY_ESC (1) .. KEY_D (31). udev's input_id builtin only tags a device
# ``ID_INPUT_KEYBOARD`` when word 0 of its key bitmap has every bit in
# 0xFFFFFFFE set, i.e. the full alphabetic block is advertised. Without that
# tag libinput never makes it a keyboard, and Wine's winebus maps the device to
# a HID keypad instead of a keyboard, so ``GetAsyncKeyState`` in the game's
# chuniio never sees our keys. Advertising the block costs nothing: we only
# ever emit the handful of codes we actually press.
KEYBOARD_KEY_BLOCK = tuple(range(1, 32))


def advertised_keys(keys: list[int] | None) -> list[int]:
    """Every key code the virtual keyboard advertises, sorted and deduplicated.

    The full ``KEY_ESC..KEY_D`` block is always included so udev tags the device
    as a keyboard; the codes we actually press are added on top.
    """

    return sorted({keymap.key_code("space"), *KEYBOARD_KEY_BLOCK, *(keys or [])})

# struct input_event is 24 bytes on 64-bit Linux: two timevals, then the event.
EVENT = struct.Struct("llHHi")


class OutputError(RuntimeError):
    """Raised when a backend cannot be started."""


class KeyboardBackend:
    name = "base"

    def press(self, code: int) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def release(self, code: int) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def set_state(self, held: set[int], wanted: set[int]) -> None:
        """Move from ``held`` to ``wanted``; backends may batch the events."""

        for code in sorted(held - wanted):
            self.release(code)
        for code in sorted(wanted - held):
            self.press(code)

    def sync(self) -> None:
        """Flush pending events, if the backend batches them."""

    def close(self) -> None:
        """Release everything and tear the device down."""

    def __enter__(self) -> "KeyboardBackend":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class DryRunKeyboard(KeyboardBackend):
    name = "dry-run"

    def __init__(self) -> None:
        self.held: set[int] = set()
        self.log: list[tuple[str, int, float]] = []

    def press(self, code: int) -> None:
        if code in self.held:
            return
        self.held.add(code)
        self.log.append(("press", code, time.monotonic()))

    def release(self, code: int) -> None:
        if code not in self.held:
            return
        self.held.discard(code)
        self.log.append(("release", code, time.monotonic()))

    def close(self) -> None:
        for code in sorted(self.held):
            self.release(code)
        self.held.clear()


class UinputKeyboard(KeyboardBackend):
    """A minimal virtual keyboard built directly on ``/dev/uinput``."""

    name = "uinput"

    def __init__(
        self,
        device: str | os.PathLike[str] = "/dev/uinput",
        name: str = "aircam virtual keyboard",
        vendor: int = 0x1209,
        product: int = 0xA1C0,
        keys: list[int] | None = None,
        phys: str = "usb-aircam/input0",
    ) -> None:
        self._path = Path(device)
        self._name = name[: UINPUT_MAX_NAME_SIZE - 1]
        self._vendor = vendor & 0xFFFF
        self._product = product & 0xFFFF
        self._phys = phys[: UINPUT_MAX_NAME_SIZE - 1]
        self._fd: int | None = None
        self._held: set[int] = set()
        self._keys = advertised_keys(keys)
        self._open()

    def _open(self) -> None:
        if not self._path.exists():
            raise OutputError(
                f"{self._path} does not exist. Load the uinput module with "
                "'sudo modprobe uinput'."
            )
        try:
            fd = os.open(self._path, os.O_WRONLY | os.O_NONBLOCK)
        except PermissionError as exc:
            raise OutputError(
                f"no write access to {self._path}. Run "
                "'sudo ./scripts/install-uinput-rule.sh' once and log in again."
            ) from exc
        except OSError as exc:
            raise OutputError(f"cannot open {self._path}: {exc}") from exc

        try:
            fcntl.ioctl(fd, UI_SET_EVBIT, EV_KEY)
            # EV_REP makes the device look like a normal keyboard to clients that
            # probe capabilities before accepting synthetic input.
            fcntl.ioctl(fd, UI_SET_EVBIT, 0x14)  # EV_REP
            for code in self._keys:
                fcntl.ioctl(fd, UI_SET_KEYBIT, code)
            if self._phys:
                self._set_phys(fd)
            setup = struct.pack(
                "HHHH80sI",
                0x03,  # BUS_USB, so clients treat it as a real keyboard
                self._vendor,
                self._product,
                1,  # version
                self._name.encode("utf-8")[: UINPUT_MAX_NAME_SIZE - 1].ljust(
                    UINPUT_MAX_NAME_SIZE, b"\0"
                ),
                0,  # input id
            )
            fcntl.ioctl(fd, UI_DEV_SETUP, setup)
            fcntl.ioctl(fd, UI_DEV_CREATE)
        except OSError as exc:
            os.close(fd)
            raise OutputError(f"cannot create virtual keyboard: {exc}") from exc

        self._fd = fd
        self._wait_ready()

    def _wait_ready(self, timeout: float = 0.5) -> None:
        """Wait until the kernel has registered the device.

        Pressing a key before the input node exists drops the event silently,
        which looks like "the game ignores the first note". Poll for the device
        name in ``/proc/bus/input/devices`` instead of sleeping blindly.
        """

        deadline = time.monotonic() + timeout
        needle = f'Name="{self._name}"'
        while time.monotonic() < deadline:
            try:
                if needle in Path("/proc/bus/input/devices").read_text(errors="ignore"):
                    return
            except OSError:
                return
            time.sleep(0.01)

    def _set_phys(self, fd: int) -> None:
        """Set the device Phys string, which is optional and best-effort.

        ``UI_SET_PHYS`` is a variable-length string ioctl; some kernels reject
        it for uinput devices, and a missing Phys only makes the device look
        slightly less like hardware, so never fail the whole backend for it.
        """

        try:
            fcntl.ioctl(fd, UI_SET_PHYS, self._phys.encode("utf-8") + b"\0")
        except OSError:
            pass

    def _emit(self, type_: int, code: int, value: int) -> None:
        if self._fd is None:
            return
        os.write(self._fd, EVENT.pack(0, 0, type_, code, value))

    def _report(self, events: list[tuple[int, int, int]]) -> None:
        """Write one key event batch followed by a single SYN_REPORT."""

        if self._fd is None or not events:
            return
        payload = b"".join(EVENT.pack(0, 0, *event) for event in events)
        payload += EVENT.pack(0, 0, EV_SYN, SYN_REPORT, 0)
        os.write(self._fd, payload)

    def set_state(self, held: set[int], wanted: set[int]) -> None:
        # One write and one SYN_REPORT for the whole transition: a zone change
        # is a single atomic report instead of two, which halves the latency
        # the game sees between release and press.
        events: list[tuple[int, int, int]] = [
            (EV_KEY, code, 0) for code in sorted(held - wanted)
        ]
        events += [(EV_KEY, code, 1) for code in sorted(wanted - held)]
        self._held = set(wanted)
        self._report(events)

    def press(self, code: int) -> None:
        if code in self._held:
            return
        self._held.add(code)
        self._report([(EV_KEY, code, 1)])

    def release(self, code: int) -> None:
        if code not in self._held:
            return
        self._held.discard(code)
        self._report([(EV_KEY, code, 0)])

    def tap(self, code: int, hold_ms: int = 8) -> None:
        """Press and release in one report pair, for ``aircam test``."""

        self._report([(EV_KEY, code, 1), (EV_KEY, code, 0)])
        _ = hold_ms

    def close(self) -> None:
        if self._fd is None:
            return
        for code in sorted(self._held):
            self.release(code)
        self._held.clear()
        try:
            fcntl.ioctl(self._fd, UI_DEV_DESTROY)
        except OSError:
            pass
        os.close(self._fd)
        self._fd = None


class YdotoolKeyboard(KeyboardBackend):
    """Talks to a running ``ydotoold`` through the ``ydotool`` CLI."""

    name = "ydotool"

    def __init__(self, binary: str = "ydotool", key_delay_ms: int = 1) -> None:
        self._binary = shutil.which(binary)
        if self._binary is None:
            raise OutputError(
                "ydotool not found. Install it with 'sudo apt install ydotool' "
                "and start 'ydotoold'."
            )
        self._delay = max(0, int(key_delay_ms))
        self._held: set[int] = set()

    def _run(self, *args: str) -> None:
        cmd = [self._binary, "key"]
        if self._delay:
            cmd += ["-d", str(self._delay)]
        cmd += list(args)
        try:
            subprocess.run(
                cmd,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=2,
            )
        except subprocess.CalledProcessError as exc:
            detail = exc.stderr.decode("utf-8", "replace").strip()
            raise OutputError(f"ydotool failed: {detail or exc}") from exc
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise OutputError(f"ydotool failed: {exc}") from exc

    def press(self, code: int) -> None:
        if code in self._held:
            return
        self._held.add(code)
        self._run(f"{code}:1")

    def release(self, code: int) -> None:
        if code not in self._held:
            return
        self._held.discard(code)
        self._run(f"{code}:0")

    def close(self) -> None:
        for code in sorted(self._held):
            self.release(code)
        self._held.clear()


def event_node(name: str) -> Path | None:
    """Find the ``/dev/input/eventN`` node the kernel created for a device name."""

    for path in sorted(Path("/sys/class/input").glob("event*/device/name")):
        try:
            if path.read_text(errors="ignore").strip() == name:
                return Path("/dev/input") / path.parent.parent.name
        except OSError:
            continue
    return None


def build_backend(cfg) -> KeyboardBackend:
    """Create the backend named by ``cfg.output.backend``."""

    if cfg.output.backend == "dry-run":
        return DryRunKeyboard()
    if cfg.output.backend == "ydotool":
        return YdotoolKeyboard()
    return UinputKeyboard(
        name=cfg.output.device_name,
        vendor=cfg.output.vendor,
        product=cfg.output.product,
        keys=[keymap.key_code(k) for k in cfg.zones.keys]
        + [keymap.key_code(cfg.zones.simple_key)]
        + [keymap.key_code(cfg.zones.left_key), keymap.key_code(cfg.zones.right_key)],
        phys=cfg.output.phys,
    )


class KeyState:
    """Turns held-zone changes into the minimal set of key events."""

    def __init__(self, backend: KeyboardBackend, codes: list[int], simple_code: int | None = None):
        self.backend = backend
        self.codes = list(codes)
        self.simple_code = simple_code
        self.held: set[int] = set()

    def _code(self, zone: int) -> int | None:
        if self.simple_code is not None:
            return self.simple_code
        if 0 <= zone < len(self.codes):
            return self.codes[zone]
        return None

    def apply(self, zones: set[int]) -> None:
        wanted = {c for c in (self._code(z) for z in zones) if c is not None}
        if wanted == self.held:
            return
        # Release first so a zone change never has two keys down at once; the
        # backend may send both in one report.
        self.backend.set_state(self.held, wanted)
        self.held = wanted

    def release_all(self) -> None:
        self.apply(set())
