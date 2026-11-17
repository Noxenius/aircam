# aircam architecture

How one camera frame becomes a held keyboard key.

```
camera ──► tracker ──► pick_hand ──► mapper / gates ──► KeyState ──► backend
  │           │            │              │                │            │
  │           │            │              │                │            └─ /dev/uinput, ydotool, dry-run
  │           │            │              │                └─ minimal press/release diff
  │           │            │              └─ height → row (clamped), or left/right gate
  │           │            └─ highest trustworthy hand wins
  │           └─ MediaPipe HandLandmarker → palm centre, identity, flow, hold-over
  └─ cv2.VideoCapture: index, device, file, or synthetic
                     │
                     └─► preview (zone band, skeleton, ghosts, HUD)
```

## Modules

| File | Responsibility | Depends on hardware |
| --- | --- | --- |
| `src/aircam/config.py` | Dataclass config, TOML read/write, validation, default keys and model URL/SHA | no |
| `src/aircam/keymap.py` | Key name → evdev code, parsed from kernel headers with a fallback table | no |
| `src/aircam/mapper.py` | `ZoneMapper` state machine, `diff_keys` | no |
| `src/aircam/hands.py` | `HandGate`, `HandGates`, `build_gates`, `split_hands` | no |
| `src/aircam/output.py` | `UinputKeyboard`, `YdotoolKeyboard`, `DryRunKeyboard`, `KeyState`, `build_backend` | yes (`/dev/uinput`, `ydotool`) |
| `src/aircam/camera.py` | `Camera`, `Frame`, `CameraError` | yes (camera or video file) |
| `src/aircam/tracker.py` | `HandTracker`, `Hand`, `pick_hand`, `ensure_model`, `ModelError` | yes (model file) |
| `src/aircam/motion.py` | `HandMotion`, `Motion` — sparse LK on a seeded palm patch | no (numpy/OpenCV only) |
| `src/aircam/side.py` | `SideTracker`, `SideBlob`, `pick_blob` — frame differencing for the side tab | no (numpy/OpenCV only) |
| `src/aircam/engine.py` | `Engine` main loop, `Calibration`, preview key handling, reload, reconnect | yes |
| `src/aircam/preview.py` | `render`, `Preview`, `OverlayState` | yes (display) |
| `src/aircam/cli.py` | argparse subcommands and the `run` default | yes |
| `src/aircam/util.py` | `silenced_stderr`, `prefer_xcb_qt` | no |

`mapper`, `hands`, `keymap`, `config` and `KeyState` are pure Python, which is
why most of the test suite needs neither a camera nor a keyboard.

## Coordinates

`y` is the normalised vertical position of the palm in the image: `0.0` at the
top edge, `1.0` at the bottom. `zones.top`/`zones.bottom` cut a band out of that
range; the band is split into `zones.count` equal rows. Row 0 is the topmost and
maps to Brokenithm air zone 4.

`ZoneMapper.position()` returns a continuous coordinate in `[0, count)` inside
the band. With `clamp = True` (the default) a hand above or below the band is
pinned to the first or last row instead of returning `None`, so reaching past
the top row keeps holding row 1 rather than releasing everything. `clamp =
False` restores the old release-on-leave behaviour.

## Choosing the hand

`pick_hand` sorts on `(weak, stale and not motion, palm_y)`: a weak candidate
loses to everything, a blind prediction loses to a real observation, and a
flow-tracked hand competes on height with a fresh detection. In `rows` mode the
winner feeds the mapper; in `hands` mode only the winner's gate receives a `y`,
so the other key stays up.

## Identity

`HandTracker._resolve_identity` settles left/right by image x before any
per-hand state is updated, with a `0.05` separation guard. MediaPipe's
handedness labels swap when two hands cross heights, and every per-label
structure (smoothing, hold-over, flow seeds) would otherwise move one hand's
history to the other. Smoothing runs after identity is settled.

## Side tab

`side.py` is a second, independent input path for a camera beside the player,
where a hand is edge-on and the landmark model is weakest. It does not detect
hands at all: it differences consecutive frames, so anything that moves in
front of the camera counts as input.

```
frame ─► grey ─► blur ─► absdiff(previous) ─► threshold ─► open ─► dilate
                                                                    │
                              blobs (highest first) ◄─ contours ◄────┘
                                    │
                          pick_blob (highest first)
                                    │
                          side_mapper.update(y) ─► KeyState
```

Only the highest moving blob drives a key, the same rule as the front path, so
a lower hand cannot double a note. A blob that stops moving keeps its last
height for `side.hold_frames` frames, which is what holds the key while a hand
rests at a height. `Engine.tab` selects the path; `p` switches it and releases
every key first. The side tab has its own `SideTracker`, its own `ZoneMapper`
(`side_mapper`) and its own frame history, so the front detection, mapper,
gates and hold-over state are never touched while it is showing.

## Missing hands

`_held_over` runs for every remembered label not detected this frame:

- optical flow (`motion.py`) reports the pixels' actual displacement, including
  a confident zero, and is preferred when available (`motion=True`);
- otherwise the last per-frame step is replayed once per missed frame;
- the limit is `still_hold_frames` for a hand that was still and `hold_frames`
  for one that was moving;
- past the limit the hand stops feeding input but stays drawn until
  `ghost_frames` runs out, then is forgotten.

## Debouncing

Three independent mechanisms, all time-injected so tests can drive them. All
three default to `0`, so the shipped path presses on the crossing frame:

- **hysteresis** — a change needs the hand to be `hysteresis * count` past the
  current zone's edges; hovering on a line keeps the current zone.
- **min_dwell** — a candidate zone must persist for `min_dwell` seconds before
  it is accepted, filtering jitter and fast passes.
- **release_delay** — a zone that was just left stays held for a few more
  milliseconds, so a quick flick still emits one clean press/release.
- **lost_grace** — if the hand disappears, the current zone is held for
  `lost_grace` seconds (default `0.12`) before everything is released.

First acquisition is immediate: raising a hand into a row presses at once.
`HandGate` in `hands.py` applies the same three knobs around a single
threshold, with `idle → pressed → releasing` states.

## Output

`KeyState.apply(zones)` computes `wanted` codes, releases `held - wanted` first,
then presses `wanted - held`. Releasing first means a zone change never has two
air keys down at the same time. `release_all()` is called on pause, on quit, on
reload, on reconnect and on any exception path.

`UinputKeyboard` opens `/dev/uinput`, sets `EV_KEY` plus one `UI_SET_KEYBIT` per
advertised key, sets `EV_REP`, calls `UI_DEV_SETUP` + `UI_DEV_CREATE`, and writes
`struct.pack("llHHi", …)` events. The advertised set is `advertised_keys()`:
the configured keys plus the whole `KEY_ESC..KEY_D` block (`1..31`). udev's
`input_id` builtin only tags a node `ID_INPUT_KEYBOARD` when word 0 of the key
bitmap covers `0xFFFFFFFE`; without that tag libinput never treats the device as
a keyboard and Wine's winebus falls back to `HID_USAGE_GENERIC_KEYPAD`, so
`GetAsyncKeyState` in the game's chuniio never sees our keys. Every transition of
one frame is batched into a single `SYN_REPORT` by `set_state`. It sleeps briefly
after creation so udev registers the node before the first event, and destroys
the device on `close()`. `event_node()` locates the resulting `/dev/input/eventN`
for `doctor --probe`.

## Model handling

`ensure_model(path)` downloads the pinned MediaPipe task file when missing and
verifies its SHA-256. `aircam download-model --url …` skips the checksum for a
custom model. `AIRCAM_MODEL` overrides the cache path.

## Preview

`render()` draws the band, per-zone key chips, the held-zone highlight, the
hatched dead zone below the last tile, every hand (`CONNECTIONS` skeleton, extra
ring when stale or weak), ghost hands when nothing is detected, and a HUD with
FPS, inference time, backend, mode and status. The HUD box is a fixed size and
position — `hud_box()` sizes it for the tallest line count the tab can reach —
and starts a gap below the tab strip.
`Preview.show()` returns `(open, key)`; the engine maps `\`/`esc` to
quit, `/` to pause, `i` to calibrate, `o` to toggle the skeleton and `m` to
mirror in `hands` mode. The window is created with `WINDOW_GUI_NORMAL`, which
drops the Qt toolbar. `--no-preview` skips all of it, which is what the service
unit and the headless tests use.

## Testing seams

`Engine` accepts injected `camera`, `tracker` and `backend`, so
`tests/test_engine.py` drives it with a fake camera that yields scripted hand
heights and a `DryRunKeyboard`. `tests/test_tracker.py` swaps in a fake
landmarker. `tests/test_mapper.py` drives `ZoneMapper` directly with explicit
timestamps. `tests/test_motion.py` feeds synthetic frames to `HandMotion`.
`tests/test_cli.py` monkeypatches the command functions, so no hardware is
touched.
