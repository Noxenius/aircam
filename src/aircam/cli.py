"""Command line interface for aircam."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

from . import __version__, config as config_mod, keymap
from .config import Config
from .util import prefer_xcb_qt


def _load(path: Path | None) -> Config:
    try:
        return config_mod.load(path)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"aircam: bad config: {exc}")


def cmd_run(args: argparse.Namespace) -> int:
    prefer_xcb_qt()
    from .engine import Engine

    cfg = _load(args.config)
    if args.camera is not None:
        cfg.camera.index = args.camera
    if args.source is not None:
        cfg.camera.source = args.source
    if args.backend is not None:
        cfg.output.backend = args.backend
    if args.mode is not None:
        cfg.zones.mode = args.mode
    if args.tab is not None:
        cfg.side.enabled = args.tab == "side"
    if args.keys is not None:
        cfg.zones = cfg.zones.with_keys(args.keys)
    if args.simple:
        cfg.zones.simple = True
    if args.left_key is not None:
        cfg.zones.left_key = args.left_key
    if args.right_key is not None:
        cfg.zones.right_key = args.right_key
    if args.threshold is not None:
        cfg.zones.threshold = args.threshold
    if args.mirror:
        cfg.zones.mirror = True
    if args.no_mirror:
        cfg.zones.mirror = False
    if args.top is not None:
        cfg.zones.top = args.top
    if args.bottom is not None:
        cfg.zones.bottom = args.bottom
    if args.model is not None:
        cfg.tracking.model = str(args.model)
    if args.preview:
        cfg.ui.preview = True
    if args.no_preview:
        cfg.ui.preview = False
    if args.hands is not None:
        cfg.tracking.num_hands = args.hands
    if cfg.zones.mode == "hands" and cfg.tracking.num_hands < 2:
        cfg.tracking.num_hands = 2
    if args.fps is not None:
        cfg.camera.fps = args.fps
    if args.width is not None:
        cfg.camera.width = args.width
    if args.height is not None:
        cfg.camera.height = args.height
    if args.fourcc is not None:
        cfg.camera.fourcc = args.fourcc
    if args.max_width is not None:
        cfg.tracking.max_width = args.max_width
    if args.gpu:
        cfg.tracking.delegate = "gpu"
    if args.cpu:
        cfg.tracking.delegate = "cpu"
    if args.smoothing is not None:
        cfg.tracking.smoothing = args.smoothing
    if args.fast_motion is not None:
        cfg.tracking.fast_motion = args.fast_motion
    if args.hold_frames is not None:
        cfg.tracking.hold_frames = args.hold_frames
    if args.still_hold_frames is not None:
        cfg.tracking.still_hold_frames = args.still_hold_frames
    if args.pad is not None:
        cfg.tracking.pad = args.pad
    if args.min_joints is not None:
        cfg.tracking.min_joints = args.min_joints
    if args.motion is not None:
        cfg.tracking.motion = args.motion
    if args.rotate is not None:
        cfg.tracking.rotate = args.rotate
    if args.sideways is not None:
        cfg.tracking.sideways = args.sideways
    if args.stats:
        cfg.ui.stats = True

    if cfg.output.backend == "uinput" and os.geteuid() != 0:
        if not os.access("/dev/uinput", os.W_OK):
            print(
                "aircam: /dev/uinput is not writable. Run "
                "'sudo ./scripts/install-uinput-rule.sh' once (then log in again), "
                "or start with --backend dry-run to test the tracker.",
                file=sys.stderr,
            )
            return 2

    if not cfg.model_path.exists():
        from .tracker import ModelError, ensure_model

        try:
            ensure_model(cfg.model_path)
        except ModelError as exc:
            print(f"aircam: {exc}", file=sys.stderr)
            return 2

    engine = Engine(cfg, preview=None)
    return engine.run()


def _probe_camera(cfg: Config, line) -> None:
    """Open the camera briefly and report the mode and rate it really gives."""

    from .camera import Camera, CameraError

    camera = Camera(cfg.camera)
    try:
        camera.open()
    except CameraError as exc:
        line("camera probe", False, str(exc))
        return
    try:
        props = camera.properties()
        width = int(props.get("width", 0) or 0)
        height = int(props.get("height", 0) or 0)
        fps = props.get("fps", 0.0) or 0.0
        line(
            "camera mode",
            True,
            f"{width}x{height} @ {fps:.0f} fps {props.get('fourcc', '')}".strip(),
        )
        started = time.perf_counter()
        frames = 0
        seen: set[int] = set()
        while time.perf_counter() - started < 1.0:
            frame = camera.read()
            if frame is None:
                break
            frames += 1
            seen.add(frame.index)
        span = max(1e-6, time.perf_counter() - started)
        measured = len(seen) / span
        # Compare against what the driver admits it can do, not the requested
        # rate: a 30 fps webcam asked for 60 should not look like a failure.
        target = min(cfg.camera.fps, fps) if fps else cfg.camera.fps
        line(
            "camera rate",
            measured >= max(10.0, target * 0.5),
            f"{measured:.1f} fps measured ({frames} reads)",
            optional=measured > 0,
        )
    finally:
        camera.close()


def _probe_keyboard(cfg: Config, line) -> None:
    """Create the virtual keyboard and check the kernel exposes a readable node."""

    from . import output as output_mod

    try:
        backend = output_mod.build_backend(cfg)
    except output_mod.OutputError as exc:
        line("keyboard device", False, str(exc))
        return
    try:
        node = output_mod.event_node(cfg.output.device_name)
        if node is None:
            line("keyboard device", False, "created but no event node appeared")
            return
        line("keyboard device", True, str(node))
        # udev applies the ACL a moment after the node appears, so poll instead
        # of racing it and reporting a false failure.
        deadline = time.monotonic() + 1.5
        readable = os.access(node, os.R_OK)
        while not readable and time.monotonic() < deadline:
            time.sleep(0.05)
            readable = os.access(node, os.R_OK)
        line(
            "keyboard readable",
            readable,
            "readable" if readable else "games cannot open it; rerun install-uinput-rule.sh",
        )
    finally:
        backend.close()


def cmd_doctor(args: argparse.Namespace) -> int:
    """Check the pieces aircam needs and print a pass/fail report."""

    cfg = _load(args.config)
    ok = True

    def line(label: str, good: bool, detail: str, optional: bool = False) -> None:
        nonlocal ok
        if good:
            mark = "ok  "
        elif optional:
            mark = "warn"
        else:
            mark = "FAIL"
            ok = False
        print(f"[{mark}] {label:<22} {detail}")

    print(f"aircam {__version__}")
    line("python", sys.version_info >= (3, 11), sys.version.split()[0])
    try:
        import numpy

        line("numpy", True, numpy.__version__)
    except ImportError:
        line("numpy", False, "pip install numpy")
    try:
        import cv2

        line("opencv", True, cv2.__version__)
    except ImportError:
        line("opencv", False, "pip install opencv-python")
    try:
        import mediapipe

        line("mediapipe", True, mediapipe.__version__)
    except ImportError:
        line("mediapipe", False, "pip install mediapipe")

    model = cfg.model_path
    model_detail = str(model) if model.exists() else "missing, run 'aircam download-model'"
    line("hand model", model.exists(), model_detail)

    uinput = Path("/dev/uinput")
    exists = uinput.exists()
    writable = exists and os.access(uinput, os.W_OK)
    line("uinput device", exists, str(uinput) if exists else "sudo modprobe uinput")
    line("uinput access", writable, "writable" if writable else "run scripts/install-uinput-rule.sh")

    ydotool = shutil.which("ydotool")
    line("ydotool (optional)", ydotool is not None, ydotool or "not installed", optional=True)

    cameras = sorted(Path("/dev").glob("video*"))
    line(
        "camera nodes",
        bool(cameras),
        ", ".join(str(c) for c in cameras) if cameras else "none found in /dev",
    )

    if args.probe and cameras:
        _probe_camera(cfg, line)
    if args.probe and writable:
        _probe_keyboard(cfg, line)

    try:
        cfg.zones.__post_init__()
        line("key mapping", True, ", ".join(cfg.zones.keys))
    except (KeyError, ValueError) as exc:
        line("key mapping", False, str(exc))

    mode = cfg.zones.mode
    if mode == "hands":
        line("zone mode", True, f"hands: {cfg.zones.left_key} / {cfg.zones.right_key}")
        line("threshold", True, f"{cfg.zones.threshold:.2f}")
    else:
        line("zone mode", True, f"rows: {cfg.zones.count}")

    return 0 if ok else 1


def cmd_calibrate(args: argparse.Namespace) -> int:
    """Record the hand band from a live camera and store it in the config."""

    prefer_xcb_qt()
    from .camera import Camera, CameraError
    from .engine import Calibration
    from .tracker import HandTracker, ModelError, pick_hand

    cfg = _load(args.config)
    if args.model is not None:
        cfg.tracking.model = str(args.model)
    calibration = Calibration(duration=args.seconds)
    tracker = HandTracker(cfg.tracking, cfg.model_path)
    camera = Camera(cfg.camera)
    try:
        camera.open()
        tracker.open()
    except (CameraError, ModelError) as exc:
        print(f"aircam: {exc}", file=sys.stderr)
        return 2

    print(f"sweep your hand from the highest air row to the lowest for {args.seconds:.0f}s")
    try:
        calibration.start()
        while True:
            frame = camera.read()
            if frame is None:
                print("aircam: camera stream ended", file=sys.stderr)
                return 2
            hands = tracker.detect(frame.image, frame.timestamp)
            hand = pick_hand(hands)
            if hand is not None:
                calibration.add(hand.palm_y)
                print(
                    f"\rhand y={hand.palm_y:.3f}  samples={len(calibration.samples):3d}  "
                    f"remaining={calibration.remaining:4.1f}s ",
                    end="",
                    flush=True,
                )
            if calibration.remaining <= 0:
                break
    finally:
        camera.close()
        tracker.close()

    print()
    if cfg.zones.mode == "hands":
        threshold = calibration.threshold()
        if threshold is None:
            print("aircam: not enough movement recorded, try again", file=sys.stderr)
            return 1
        cfg.zones.threshold = threshold
        path = cfg.save(args.config)
        print(f"two-hand threshold {threshold:.3f} saved to {path}")
        return 0
    result = calibration.finish()
    if result is None:
        print("aircam: not enough movement recorded, try again", file=sys.stderr)
        return 1
    top, bottom = result
    cfg.zones.top = top
    cfg.zones.bottom = bottom
    path = cfg.save(args.config)
    print(f"zone band {top:.3f} .. {bottom:.3f} saved to {path}")
    return 0


def cmd_download_model(args: argparse.Namespace) -> int:
    from .tracker import ModelError, ensure_model

    cfg = _load(args.config)
    path = Path(args.model) if args.model else cfg.model_path
    try:
        if args.url:
            # A custom URL is not the pinned model, so skip the checksum.
            result = ensure_model(path, url=args.url, sha256="")
        else:
            result = ensure_model(path)
    except ModelError as exc:
        print(f"aircam: {exc}", file=sys.stderr)
        return 1
    print(result)
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    cfg = _load(args.config)
    if args.action == "path":
        print(cfg.path or config_mod.default_config_path())
        return 0
    if args.action == "show":
        print(config_mod.to_toml(cfg))
        return 0
    path = cfg.save(args.config)
    print(path)
    return 0


def cmd_keys(args: argparse.Namespace) -> int:
    if args.search:
        for name in keymap.search(args.search):
            print(name)
        return 0
    if args.name:
        try:
            print(keymap.key_code(args.name))
        except KeyError as exc:
            print(f"aircam: {exc}", file=sys.stderr)
            return 1
        return 0
    for name, code in sorted(keymap.key_table().items(), key=lambda kv: kv[1]):
        print(f"{code:5d}  {name}")
    return 0


def cmd_test(args: argparse.Namespace) -> int:
    """Press each air key in turn, to check the game sees the device."""

    from . import output as output_mod

    cfg = _load(args.config)
    if args.backend is not None:
        cfg.output.backend = args.backend
    if cfg.zones.mode == "hands":
        names = [cfg.zones.left_key, cfg.zones.right_key]
    else:
        names = list(cfg.zones.keys)
    codes = [keymap.key_code(k) for k in names]
    try:
        backend = output_mod.build_backend(cfg)
    except output_mod.OutputError as exc:
        print(f"aircam: {exc}", file=sys.stderr)
        return 2
    print(f"backend {backend.name}: pressing {len(codes)} keys for 0.25s each")
    try:
        for name, code in zip(names, codes):
            print(f"  {name}", flush=True)
            backend.set_state(set(), {code})
            time.sleep(0.25)
            backend.set_state({code}, set())
            time.sleep(0.1)
    finally:
        backend.close()
    print("done")
    return 0


def cmd_write_config(args: argparse.Namespace) -> int:
    cfg = Config()
    if getattr(args, "mode", None):
        cfg.zones.mode = args.mode
        if args.mode == "hands":
            cfg.tracking.num_hands = 2
    target = args.path or args.config
    if target:
        cfg.path = Path(target)
    path = cfg.save(target)
    print(path)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aircam",
        description="Hold keyboard keys by moving your hand up and down in front of a webcam.",
    )
    parser.add_argument("--version", action="version", version=f"aircam {__version__}")
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=None,
        help="config file (default: ~/.config/aircam/config.toml)",
    )
    subs = parser.add_subparsers(dest="command")

    run = subs.add_parser("run", help="track hands and hold keys (default)")
    run.add_argument("--camera", type=int, help="camera index, e.g. 0")
    run.add_argument("--source", help="video file, device path, or 'synthetic'")
    run.add_argument("--backend", choices=["uinput", "ydotool", "dry-run"])
    run.add_argument("--mode", choices=["rows", "hands"],
                     help="rows: six height zones; hands: left/right threshold gates")
    run.add_argument("--tab", choices=["front", "side"],
                     help="start on the front (hand landmarks) or side (movement) tab")
    run.add_argument("--keys", nargs="+", metavar="KEY", help="one key per air zone, top first")
    run.add_argument("--simple", action="store_true", help="one key for the whole band")
    run.add_argument("--left-key", help="key held while the left hand is above the line")
    run.add_argument("--right-key", help="key held while the right hand is above the line")
    run.add_argument("--threshold", type=float, help="two-hand press line as a 0..1 fraction")
    run.add_argument("--mirror", action="store_true", help="swap the left and right hand")
    run.add_argument("--no-mirror", action="store_true", help="force mirror off for this run")
    run.add_argument("--hands", type=int, choices=[1, 2, 3, 4],
                     help="hands to detect; two-hand mode needs 2")
    run.add_argument("--fps", type=int, help="requested capture rate, e.g. 60")
    run.add_argument("--width", type=int, help="requested capture width")
    run.add_argument("--height", type=int, help="requested capture height")
    run.add_argument("--fourcc", help="capture pixel format, e.g. MJPG or YUYV")
    run.add_argument("--max-width", type=int,
                     help="downscale frames to this width before inference (0 = off)")
    run.add_argument("--gpu", action="store_true", help="use the GPU delegate")
    run.add_argument("--cpu", action="store_true", help="force the CPU delegate")
    run.add_argument("--smoothing", type=float, help="0 = raw, 0.9 = very smooth")
    run.add_argument("--fast-motion", type=float, dest="fast_motion",
                     help="per-frame move that bypasses smoothing (0 = never)")
    run.add_argument("--hold-frames", type=int, dest="hold_frames",
                     help="frames to guess a missed hand forward along its motion")
    run.add_argument("--still-hold-frames", type=int, dest="still_hold_frames",
                     help="frames to hold a missed idle hand (default 12)")
    run.add_argument("--pad", type=float,
                     help="border fraction added when a close hand is missed (0 = off)")
    run.add_argument("--min-joints", type=float, dest="min_joints",
                     help="fraction of the 21 joints a detection needs to be trusted (0 = off)")
    run.add_argument("--motion", dest="motion", action="store_true", default=None,
                     help="follow a missed hand by local optical flow (default on)")
    run.add_argument("--no-motion", dest="motion", action="store_false",
                     help="predict a missed hand from its last step only")
    run.add_argument("--rotate", type=int, choices=[0, 90, 180, 270],
                     help="rotate frames before detection (camera mounted sideways)")
    run.add_argument("--sideways", dest="sideways", action="store_true", default=None,
                     help="retry a missed hand turned 90/270 (default on)")
    run.add_argument("--no-sideways", dest="sideways", action="store_false",
                     help="single-pass detection only, lowest latency")
    run.add_argument("--stats", action="store_true",
                     help="print fps, inference time and frame-to-key latency each second")
    run.add_argument("--top", type=float, help="top of the band as a 0..1 fraction")
    run.add_argument("--bottom", type=float, help="bottom of the band as a 0..1 fraction")
    run.add_argument("--model", type=Path, help="path to hand_landmarker.task")
    run.add_argument("--preview", action="store_true", help="force the preview window")
    run.add_argument("--no-preview", action="store_true", help="headless mode")
    run.set_defaults(func=lambda a: cmd_run(a))

    doctor = subs.add_parser("doctor", help="check camera, model, keys and permissions")
    doctor.add_argument("--probe", action="store_true",
                        help="open the camera for a second and report its real mode and rate")
    doctor.set_defaults(func=cmd_doctor)

    calibrate = subs.add_parser("calibrate", help="record the hand band from the camera")
    calibrate.add_argument("--seconds", type=float, default=5.0)
    calibrate.add_argument("--model", type=Path)
    calibrate.set_defaults(func=cmd_calibrate)

    model = subs.add_parser("download-model", help="fetch the MediaPipe hand model")
    model.add_argument("--model", type=Path)
    model.add_argument("--url")
    model.set_defaults(func=cmd_download_model)

    conf = subs.add_parser("config", help="show or save the configuration")
    conf.add_argument("action", choices=["show", "path", "save"], nargs="?", default="show")
    conf.set_defaults(func=cmd_config)

    init = subs.add_parser("init", help="write a default config file")
    init.add_argument("--path", type=Path)
    init.add_argument("--mode", choices=["rows", "hands"], help="default zone mode")
    init.set_defaults(func=cmd_write_config)

    keys = subs.add_parser("keys", help="list key names or resolve one")
    keys.add_argument("--search", help="filter key names")
    keys.add_argument("--name", help="print the evdev code for a key name")
    keys.set_defaults(func=cmd_keys)

    test = subs.add_parser("test", help="press every air key once")
    test.add_argument("--backend", choices=["uinput", "ydotool", "dry-run"])
    test.set_defaults(func=cmd_test)

    return parser


SUBCOMMANDS = {"run", "doctor", "calibrate", "download-model", "config", "init", "keys", "test"}


def _with_default_command(argv: list[str]) -> list[str]:
    """Insert ``run`` after the global options when no subcommand is given."""

    out: list[str] = []
    i = 0
    while i < len(argv):
        token = argv[i]
        if token in SUBCOMMANDS:
            return argv
        if token in ("-c", "--config"):
            out.extend(argv[i:i + 2])
            i += 2
            continue
        if token.startswith("--config="):
            out.append(token)
            i += 1
            continue
        if token in ("-h", "--help", "--version"):
            return argv
        break
    return out + ["run"] + argv[i:]


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    raw = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(_with_default_command(raw))
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
