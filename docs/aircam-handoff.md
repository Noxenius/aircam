# aircam — handoff

Everything needed to pick this up again later: what it is, how it is installed,
how one camera frame becomes a held key, every tuning knob, what was measured,
and what is still broken.

Version at time of writing: **0.8.4** (`eacad16` for 0.6.0 plus the HUD
polish, the segatools keys, the indefinite hold, the single-row rule and the
free preview controls). Test suite: **211 passed**, `pyflakes` clean.

- Source: [`src/aircam/`](../src/aircam/)
- User-facing docs: [`README.md`](../README.md)
- Module map: [`aircam-architecture.md`](aircam-architecture.md)

---

## 1. What it is

`aircam` turns hand height in front of a webcam into CHUNITHM air-note input on
Ubuntu. The camera sits beside (or above) the iPad and looks sideways at the
player. MediaPipe's hand landmark model reports where the hands are; the height
of the palm is mapped to an air row (or to a per-hand threshold gate), and the
matching key is held down through `/dev/uinput`, so the game sees an ordinary
USB keyboard. No iPad app, no network, no extra hardware.

It is the second of the two air-input routes in this repo. `chuni-controller/`
is the iPad app; the two are not used together.

Design priority, in order:

1. **Latency and framerate** over accuracy.
2. Only the hand's **height** matters — never the skeleton, the pose, or the
   distance.
3. Input must fire on the frame the height line reaches a tile.
4. A hand must be **visible on screen at all times**, even when nothing is
   detected.
5. It must **never pause itself**, and it must never drop a key because the hand
   left the calibrated band.

---

## 2. Install, service and udev

### One-time setup

```bash
sudo apt install python3-venv libxcb-cursor0   # venv + Qt/xcb for the preview
./scripts/install-user-service.sh --no-service   # private venv + ~/.local/bin/aircam
sudo ./scripts/install-uinput-rule.sh            # /dev/uinput + event-node ACL
aircam doctor --probe                            # camera, model, keys, device node
```

`install-uinput-rule.sh` writes `/etc/udev/rules.d/60-aircam-uinput.rules` with
two rules:

- `KERNEL=="uinput"` → `MODE="0660"`, `GROUP="input"`, `TAG+="uaccess"`,
  `TAG+="udev-acl"`, so the user can create the virtual keyboard.
- `SUBSYSTEM=="input", KERNEL=="event*", ATTRS{name}=="aircam virtual keyboard"`
  → same, so games and Wine/Proton can **read** the node. They enumerate
  `/dev/input/event*` and silently skip anything they cannot open, which looks
  exactly like "the game ignores my keys".

It also applies `setfacl` to `/dev/uinput` and to any existing aircam event node,
because `uaccess` is not applied in every session type. The ACL on a freshly
created event node shows up about 0.2 s after creation; `aircam doctor --probe`
polls for it.

### Runtime layout

| Thing | Path |
| --- | --- |
| Runtime venv | `~/.local/share/aircam/venv` |
| Launcher | `~/.local/bin/aircam` (symlink into the venv) |
| Config | `~/.config/aircam/config.toml` |
| Model cache | `~/.cache/aircam/hand_landmarker.task` |
| systemd unit | `~/.config/systemd/user/aircam.service` |
| udev rule | `/etc/udev/rules.d/60-aircam-uinput.rules` |

The unit is `Type=simple`, `After=`/`PartOf=graphical-session.target`,
`ExecStart=$HOME/.local/bin/aircam run`, `ExecReload=/bin/kill -HUP $MAINPID`,
`Restart=on-failure`, `RestartSec=2`, and passes `DISPLAY`, `WAYLAND_DISPLAY`,
`XDG_RUNTIME_DIR`, `XAUTHORITY`, `DBUS_SESSION_BUS_ADDRESS` through so the
preview can open.

### Reinstalling after a source change

```bash
./scripts/install-user-service.sh
systemctl --user daemon-reload
systemctl --user restart aircam.service
systemctl --user is-active aircam.service
~/.local/bin/aircam --version
```

`install-user-service.sh` recreates the venv from the working tree, so the
installed copy always matches the checkout. Do this after every version bump;
`aircam --version` is the check that it took.

### Service commands

```bash
systemctl --user status aircam.service
systemctl --user reload aircam.service     # re-read config.toml, keep the camera
systemctl --user restart aircam.service
journalctl --user -u aircam.service -f
```

The config is also hot-reloaded on its own: the engine stats the file once a
second and applies changes without reopening the camera. `SIGHUP` forces the
same path. `SIGTERM` releases all keys and exits cleanly.

---

## 3. CLI

`aircam` with no subcommand is `aircam run`.

| command | purpose |
| --- | --- |
| `aircam run` | track hands and hold keys |
| `aircam doctor` | check camera, model, uinput access and key names |
| `aircam doctor --probe` | also open the camera and keyboard once and report what they really do |
| `aircam calibrate --seconds 5` | record the height band or the two-hand threshold |
| `aircam test` | press each air key once |
| `aircam keys [--name dot] [--search ...]` | list key names / resolve one evdev code |
| `aircam download-model` | fetch the MediaPipe task file |
| `aircam config show\|path\|save` | inspect or rewrite the config |
| `aircam init [--mode hands]` | write a default config file |

### `run` flags

| flag | effect |
| --- | --- |
| `--camera N` | camera index |
| `--source PATH` | video file, device path, or `synthetic` |
| `--backend uinput\|ydotool\|dry-run` | output backend |
| `--mode rows\|hands` | six height rows, or left/right threshold gates |
| `--tab front\|side` | start on the hand landmark tab or the movement tab |
| `--keys K...` | one key per row, top first |
| `--simple` | one key for the whole band (`zones.simple_key`, default `space`) |
| `--left-key` / `--right-key` | keys for the two-hand mode |
| `--threshold F` | two-hand press line, `0..1` |
| `--mirror` / `--no-mirror` | swap left and right |
| `--hands 1..4` | hands to detect (two-hand mode needs 2) |
| `--fps` `--width` `--height` `--fourcc` | requested capture mode |
| `--max-width` | downscale before inference (`0` = off) |
| `--gpu` / `--cpu` | inference delegate |
| `--smoothing` | `0` = raw, `0.9` = very smooth |
| `--fast-motion` | per-frame move that bypasses smoothing |
| `--hold-frames` | frames to guess a missed hand forward along its motion |
| `--still-hold-frames` | frames to hold a missed idle hand |
| `--pad` | border fraction added when a close hand is missed |
| `--min-joints` | fraction of the 21 joints a detection needs to be trusted |
| `--motion` / `--no-motion` | optical-flow follow of a missed hand |
| `--rotate 0\|90\|180\|270` | turn every frame (camera mounted on its side) |
| `--sideways` / `--no-sideways` | retry a missed hand turned 90/270 |
| `--top` / `--bottom` | the band, in image fractions |
| `--stats` | print fps, inference ms and frame-to-key ms every second |
| `--preview` / `--no-preview` | force the window on or off |
| `--model PATH` | override the task file |

`AIRCAM_CONFIG` and `AIRCAM_MODEL` override the config and model paths, which is
what the tests and the fake-`HOME` install use.

---

## 4. Configuration defaults

`aircam config show` prints the effective values; `aircam config save` rewrites
`~/.config/aircam/config.toml` from the defaults (that is how new keys get added
to an existing file). Unknown keys in the file are ignored, and every value is
clamped/validated in `__post_init__`.

### `[camera]`

| key | default | notes |
| --- | --- | --- |
| `index` | `0` | |
| `source` | `""` | file, device path, or `synthetic`; wins over `index` |
| `width` / `height` | `320` / `240` | the single biggest framerate win on a cheap webcam |
| `fps` | `60` | requested; the driver may cap it |
| `fourcc` | `"MJPG"` | many webcams only reach their max rate in MJPG |
| `buffer_size` | `1` | driver buffer depth; `1` keeps latency minimal |
| `threaded` | `true` | grab on a background thread, always use the newest frame |
| `flip_vertical` | `false` | camera mounted upside down |
| `loop_file` | `false` | loop a video file |
| `reconnect_attempts` | `5` | `0` = exit on the first drop |
| `reconnect_delay` | `1.0` | seconds between attempts |

### `[tracking]`

| key | default | notes |
| --- | --- | --- |
| `model` | `""` | empty = `~/.cache/aircam/hand_landmarker.task` |
| `num_hands` | `2` | two-hand mode needs 2; never more than needed |
| `hand` | `"any"` | `any`, `left`, `right` |
| `min_detection_confidence` | `0.4` | |
| `min_presence_confidence` | `0.4` | |
| `min_tracking_confidence` | `0.4` | |
| `smoothing` | `0.15` | EMA alpha; pure added latency, kept low |
| `min_hand_scale` | `0.0` | below this span a detection is flagged weak |
| `fast_motion` | `0.05` | per-frame move that skips smoothing |
| `hold_frames` | `3` | frames a missed **moving** hand is guessed forward |
| `still_hold_frames` | `12` | frames a missed **idle** hand is held |
| `max_width` | `320` | downscale before inference (`0` = off) |
| `delegate` | `"cpu"` | `gpu` unavailable in this MediaPipe build |
| `rotate` | `0` | `0/90/180/270`, turn every frame |
| `sideways` | `true` | retry a miss turned 90/270 |
| `pad` | `0.18` | replicated border fraction on a miss (`0` = off) |
| `ghost_frames` | `40` | frames the last known hand stays drawn |
| `min_joints` | `0.5` | fraction of 21 joints needed to trust a detection |
| `motion` | `true` | local optical flow follow of a missed hand |

### `[zones]`

| key | default | notes |
| --- | --- | --- |
| `count` | `6` | rows; `zones.keys` must have exactly this many entries |
| `top` / `bottom` | `0.06` / `0.94` | the band, in image fractions |
| `keys` | `["b", "n", "c", "v", "z", "x"]` | top first (segatools `IR_4..IR_1`) |
| `simple` | `false` | collapse all rows into one key |
| `simple_key` | `"space"` | |
| `hysteresis` | `0.0` | sticky band; `0` = press on the crossing frame |
| `release_delay_ms` | `0` | `0` = release instantly; applies after the hand leaves the band |
| `min_dwell_ms` | `0` | `0` = accept a new row immediately |
| `dead_zone` | `0.06` | untiled strip at the bottom; a hand there holds nothing |
| `hold_ms` | `0` | how long a stopped hand keeps its key (`0` = indefinitely) |
| `mode` | `"rows"` | `rows` or `hands` |
| `left_key` / `right_key` | `"a"` / `"b"` | two-hand mode |
| `threshold` | `0.5` | two-hand press line |
| `mirror` | `false` | swap left and right |

| `side` | `enabled` | `false` | start on the side tab instead of the front one |
| `side` | `threshold` | `20` | per-pixel difference that counts as movement (grey levels) |
| `side` | `min_area` | `0.002` | smallest moving blob worth reporting, as a frame fraction |
| `side` | `blur` | `5` | odd blur kernel before differencing (`0` = off) |
| `side` | `dilate` | `2` | dilation passes, so a thin moving edge becomes one blob |
| `side` | `hold_frames` | `6` | frames a stopped blob keeps its height held |

### `[output]`

| key | default | notes |
| --- | --- | --- |
| `backend` | `"uinput"` | `uinput`, `ydotool`, `dry-run` |
| `device_name` | `"aircam virtual keyboard"` | max 79 chars |
| `vendor` / `product` | `0x1209` / `0xA1C0` | |
| `phys` | `"usb-aircam/input0"` | best effort, see limitations |

### `[ui]`

| key | default | notes |
| --- | --- | --- |
| `preview` | `true` | |
| `show_skeleton` | `true` | `;` toggles it |
| `window` | `"aircam"` | |
| `scale` | `1.0` | `0.25 .. 2.0` |
| `preview_fps` | `30.0` | redraw rate; `0` = every frame |
| `stats` | `false` | same as `--stats` |

The default path is deliberately undebounced: the key changes on the frame the
hand line enters a tile. `hysteresis`, `min_dwell_ms` and `release_delay_ms` are
opt-in steadiness knobs that each cost latency. Only one row is ever held: the
highest one, so a release delay cannot keep a lower row down while the hand is
already higher up. Two knobs are on by default:
`hold_ms` keeps a zone held when the hand stops in the air (the landmark model
drops a still hand, so silence must not release), and `dead_zone` is an untiled
strip at the bottom of the band where a hand holds nothing at all, so lowering
the hand out of the play area releases instead of pinning to the last row.

---

## 5. Tracking pipeline

```
camera ─► tracker.detect ─► resolve_identity ─► smooth ─► remember/seed
             │                                              │
             │                                     held_over (flow/step)
             ▼                                              ▼
        pick_hand ─► Engine._zones_for ─► mapper / gates ─► KeyState ─► backend
             │                                    │
             └──────────► preview ◄───────────────┘
```

### 5.1 Capture (`camera.py`)

`cv2.VideoCapture` with `CAP_V4L2`, `CAP_PROP_FOURCC`, `CAP_PROP_BUFFERSIZE=1`.
In threaded mode a background thread grabs continuously and only the newest
frame is kept, so the input loop never processes a stale buffer. A `None` read
triggers `Engine._reconnect`, which reopens the device up to
`camera.reconnect_attempts` times, resetting the tracker, mapper and gates and
releasing all keys in between.

### 5.2 Detection (`tracker.py`)

`HandLandmarker` in `VIDEO` mode with the pinned task file (SHA-256
`fbc2a300…cde1`). Frames are downscaled to `tracking.max_width`, converted with
`cv2.cvtColor` (no extra copy), and passed to `detect_for_video`.

Per detection:

- palm centre = mean of landmarks `0, 5, 9, 13, 17`;
- `span` = larger of the x/y extent of the 21 points;
- `joints` = number of landmarks whose presence/visibility is ≥ 0.5;
- `weak = span < min_hand_scale or joints < 21 * min_joints`.

Retry ladder, only on an empty result so the fast path keeps its latency:

1. plain pass at `rotate + remembered orientation`;
2. padded pass (`tracking.pad`) — a hand filling the frame needs margin;
3. sideways passes at `+90` and `+270` — an edge-on hand is what the model is
   worst at. The orientation that worked is remembered.

Backoff uses `_base_misses` (frames the *plain* pass missed, not frames that
ended up empty): the pad retry runs while `_base_misses < 6` and then every 8th
frame; the sideways retries while `< 6` and then every 4th. After 6 idle frames
with nothing found, the remembered orientation is forgotten.

`landmarks=False` on the no-preview path skips building the 21-point list; only
the palm height drives input.

### 5.3 Identity (`_resolve_identity`)

MediaPipe labels handedness per frame, and when two hands cross heights the
labels can swap. Hold-over, flow seeds and smoothing are all keyed by label, so
a swap would hand one hand's history to the other: the tracked hand jumps across
the frame and the raised hand is lost.

Identity is therefore settled **by image x** before any per-hand state is
updated — the leftmost hand is the left hand — with a `0.05` separation guard so
hands stacked behind each other keep the model's labels. Smoothing runs *after*
this, so a swapped label cannot blend one hand into the other's history either.

### 5.4 Smoothing and memory

`_smooth` is an EMA with alpha `tracking.smoothing`. If the per-frame step is at
least `tracking.fast_motion`, the raw position is used instead, so a fast sweep
never trails the hand. `_remember` stores the last hand, its per-frame step and
the timestamp per label; `ghosts()` replays those positions for the preview.

### 5.5 Optical flow (`motion.py`)

`HandMotion.update(frame)` runs sparse Lucas–Kanade on at most 20 corners per
seeded label, with forward–backward validation, at most 320 px wide. It returns
per-frame `dx/dy` in original-image coordinates, **including a confident zero**
— a hand that stopped stops being predicted forward. Features are only ever
acquired by `seed()` from a real detection, never from the frame, so a moving
chair or sleeve cannot become a hand. A failed track drops its features and
needs a new detection.

### 5.6 Hold-over (`_held_over`)

For each remembered label not seen this frame:

- if flow has an answer, advance by exactly that displacement, `motion=True`,
  and store it as the new step;
- otherwise replay the last per-frame step, `motion=False`, advancing once per
  missed frame (frame-rate independent, not per elapsed second).

The limit depends on whether the hand was moving: `still_hold_frames` when the
last step was below `fast_motion * 0.2`, otherwise `hold_frames`. Past the limit
the hand stops feeding input but stays drawn until `ghost_frames` runs out, then
is forgotten entirely.

Motion wins over position on purpose: a hand that was still stays still, and a
hand that was flicking keeps flicking at the speed it had, which is what
registers the note it was reaching for.

### 5.7 Choosing the driving hand (`pick_hand`)

```python
min(hands, key=lambda h: (h.weak, h.stale and not h.motion, h.palm_y))
```

Weak candidates lose to everything. A blind prediction loses to a real
observation. A flow-tracked hand is an observation, so it competes on **height**
with a fresh detection — otherwise a raised hand the model briefly drops would
lose the row to a lower hand the moment it crossed above it.

### 5.8 Zones (`engine._zones_for`)

- `rows` mode: `mapper.update(driving.palm_y, now)`; every hand is tracked and
  drawn, the highest one picks the row.
- `hands` mode: `split_hands` → optional `mirror` → `pick_hand`; only the
  driving hand's gate gets a `y`, so the other key stays up.

`ZoneMapper.position` **clamps** out-of-band heights to the nearest row
(`clamp=True`), so reaching past the top row keeps holding row 1 instead of
releasing. `lost_grace` (0.12 s) keeps the current row while `y` is `None`.
First acquisition is instant.

`HandGate` is the dirtnithm state machine: `idle → pressed` on crossing above
`threshold - hysteresis`, `pressed → releasing` below `threshold + hysteresis`,
and `releasing → pressed` if the hand comes back up before `release_delay`.

### 5.9 Output (`output.py`)

`KeyState.apply(zones)` diffs the wanted evdev codes against the held set,
releases first, then presses, and calls `backend.set_state(held, wanted)` only
when the set actually changes. `UinputKeyboard` batches every transition of one
frame into a single `SYN_REPORT`. `release_all()` runs on pause, quit, reload and
every exception path.

The device is created with `BUS_USB`, `EV_KEY` bits for every configured key,
`EV_REP`, best-effort `UI_SET_PHYS`, then `UI_DEV_SETUP` + `UI_DEV_CREATE`.
`event_node()` finds the `/dev/input/eventN` node for `doctor --probe`.

### 5.9 Side tab (`side.py`)

A second, independent input path for a camera beside the player, where the hand
is edge-on and the landmark model is weakest. It does not detect hands: it
differences consecutive frames, so anything that moves counts as input.

```
frame ─► grey ─► blur ─► absdiff(previous) ─► threshold ─► open ─► dilate
                                                                    │
                              blobs (highest first) ◄─ contours ◄────┘
                                    │
                          pick_blob (highest first)
                                    │
                          side_mapper.update(y) ─► KeyState
```

Only the highest moving blob drives a key, so a lower hand cannot double a
note. A blob that stops moving keeps its last height for `side.hold_frames`
frames, which holds the key while a hand rests at a height. `Engine.tab`
selects the path; `.` switches it and releases every key first. The side tab
owns its `SideTracker`, its `ZoneMapper` (`side_mapper`) and its frame history,
so the front detection, mapper, gates and hold-over state are untouched while
it is showing.

### 5.10 Preview (`preview.py`)

One tile per keybind, lit when the palm line enters it; the horizontal hand
height line; every hand drawn (yellow = driving, orange = other); a ring on
stale/weak hands; HUD with fps, inference ms, backend, mode and `PAUSED`; a
legend. The HUD box has a fixed size and position (`hud_box()`), a gap below the
tab strip, and a narrower background than the frame. The bottom-left line is
only for calibration and skeleton notices, and it fades after
`NOTICE_SECONDS`. The window uses `WINDOW_NORMAL | WINDOW_GUI_NORMAL`, which
removes the Qt toolbar (pan/zoom/save) and status bar.

Keys: `/` pause, `.` switch tab, `'` calibrate, `;` skeleton, `m` mirror (hands
mode only), `\` quit (also `Esc`). The engine ignores any character that is
one of its own air keys (`_is_air_key` / `_collect_air_codes`), because the
virtual keyboard types into the focused window — usually the preview.

---

## 6. Tuning knobs

| symptom | knob | direction |
| --- | --- | --- |
| key trails a fast hand | `tracking.fast_motion` | lower |
| key stutters on a fast flick | `tracking.hold_frames` | raise (3 → 5) |
| idle hand blinks in and out | `tracking.still_hold_frames` | raise (12 → 20) |
| hand disappears from the preview | `tracking.ghost_frames` | raise |
| hand against the lens is missed | `tracking.pad` | raise (0.18 → 0.3) |
| chair/sleeve steals the row | `tracking.min_joints` | raise (0.5 → 0.7) |
| a flick is not followed | `tracking.motion` | keep on |
| edge-on hand not found | `tracking.sideways`, `tracking.rotate` | on / 90 or 270 |
| boundary rattles keys | `zones.hysteresis`, `zones.min_dwell_ms` | raise (costs latency) |
| key drops past the top row | `mapper.clamp` | keep `True` |
| too slow | `camera.width/height`, `tracking.max_width`, `num_hands` | lower |
| left/right swapped | `zones.mirror` or `m` | toggle |

`hold_frames = 0` releases the instant a hand disappears. `motion = false`
falls back to pure step prediction. `sideways = false` is the lowest-latency
single-pass mode, at the cost of edge-on hands.

---

## 7. Measured performance

On this box (`/dev/video0` = `USB Camera: USB Camera`, ALi Corp Newmine, MJPG,
30 fps max):

| metric | value |
| --- | --- |
| capture, 320x240 MJPG | ~25 fps |
| capture, 640x480 MJPG | ~12.5 fps |
| end-to-end, idle | 22–25 fps |
| inference, 1 hand | 16–30 ms |
| inference, 2 hands | 25–45 ms |
| frame → key | ~30–40 ms |
| optical flow overhead | ~1.3–2.6 ms/frame |
| aircam CPU alone | ~78 % of one core |

Stats runs taken while opencode or a browser is busy show 11–20 fps and 110 ms
spikes. Check `uptime` and `ps -eo pcpu,comm --sort=-pcpu | head` before calling
that a regression; aircam alone sustains the numbers above.

---

## 8. Verification

```bash
/tmp/opencode/flakevenv/bin/python -m pyflakes src tests
SP=$(ls -d ~/.local/share/aircam/venv/lib/python*/site-packages)
PYTHONPATH="$SP" python3 -m pytest -q                # 211 passed
~/.local/bin/aircam --version                       # aircam 0.8.4
systemctl --user is-active aircam.service           # active
```

Headless end-to-end without hardware:

```bash
aircam run --source synthetic --backend dry-run --no-preview --stats
```

With the real camera (stop the service first — it holds `/dev/video0`):

```bash
systemctl --user stop aircam.service
aircam doctor --probe
aircam run --stats
systemctl --user start aircam.service
```

`doctor --probe` reports the camera's real mode and rate, the virtual keyboard's
event node, whether the user can read it (polling for the ACL), and a measured
camera rate.

Tests that pin the behaviour described above:

| file | covers |
| --- | --- |
| `tests/test_tracker.py` | palm height, sideways, pad, hold-over, motion, weak/joints, crossing identity, `pick_hand` |
| `tests/test_motion.py` | optical-flow tracking, rejection, aliasing |
| `tests/test_engine.py` | highest-hand rows/hands, row-4 clamp, no self-pause, air-key filter, crossing, reload, reconnect |
| `tests/test_mapper.py` | band, clamp, hysteresis, dwell, release delay, `lost_grace` |
| `tests/test_hands.py` | gate state machine, mirror, `split_hands` |
| `tests/test_output.py` | `KeyState` diffing, batching, backend selection |
| `tests/test_cli.py` | subcommands, flag plumbing |

---

## 9. Known limitations and blockers

- **GPU delegate unavailable.** `tracking.delegate = "gpu"` fails because
  MediaPipe's `kGpuService` is missing in this build. CPU only.
- **Camera cannot reach 60 fps.** The device reports 30 fps max regardless of
  requested fps or FourCC; 320x240 is the practical maximum.
- **`doctor --probe` cannot open the camera while the service runs.** Stop
  `aircam.service` first.
- **`UI_SET_PHYS` returns `EINVAL`** on this kernel. It stays best-effort and the
  failure is swallowed; the device still presents as `BUS_USB` with `EV_REP`.
- **No live gameplay test in this session.** The pipeline was verified with the
  real camera and `--stats`, and the game now boots past the I/O check to the
  slider screen with aircam and backflow running, but no song has been played
  with the virtual keyboard yet.
- **`ydotool` backend untested** beyond import (not installed).
- **MediaPipe native logging** is silenced by `util.silenced_stderr`; a raw
  `Camera.open()` outside that context still prints one harmless
  `ioctl(VIDIOC_QBUF): Bad file descriptor`.
- **Row keys and preview controls collide** if remapped onto `i`, `o` or `m`;
  the engine filters its own air keys, but the shipped controls are picked to
  stay off every segatools binding: `z x c v b n` (IR) and
  `a s d f g h j k l q w e r t y u` (slider cells) are all taken.
- **`ERROR 6401` / `I/O ボードがありません` is a backflow bug, not an aircam one.**
  backflow's `uinput` builder never called `.vendor()`/`.product()`/`.bus()`, and
  `uinput 0.1.3` leaves `uinput_user_dev.id` zeroed, so its keyboard, mouse and
  gamepad all came up as `0000:0000`. Wine builds the HID instance path from
  `VID_xxxx&PID_xxxx`, so all three collapsed onto one
  `HID\VID_0000&PID_0000` node and only one interface was enumerated; the
  leftover registry keys then survived backflow exiting. Fixed in backflow
  `10f8a8b`: `BUS_USB`, vendor `0x1209`, products `0xA1C1`/`0xA1C2`/`0xA1C3`.
  aircam is unaffected because it already claims `1209:a1c0`.

---

## 10. Version history

| version | change |
| --- | --- |
| 0.3.0 | baseline: rows mode, preview, uinput, calibration, doctor |
| 0.4.0 | ghost hands, padded retry, no self-pause, clamp |
| 0.4.1 | pause moved off `p` |
| 0.4.2 | pause `/`, quit `\` |
| 0.5.0 | optical flow, idle hold, joint gate, motion-forward guessing |
| 0.5.1 | crossing identity: both hands stay registered through a height crossing |
| 0.6.0 | side tab: frame-difference movement input, highest blob wins, hold at height |
| 0.6.1 | fixed-size HUD box, spaced below the tabs, fading calibration/skeleton notice |
| 0.7.0 | hold a stopped hand's key; untiled bottom dead zone releases instead of clamping |
| 0.8.0 | segatools air keys (`b n c v z x`), calibrate moved to `k`, highest hand always wins, indefinite hold |
| 0.8.1 | one row at a time: a top tile ignores the rows below it, per-blob side hold |
| 0.8.2 | preview controls moved off every segatools binding (`q` no longer quits) |
| 0.8.3 | advertise `KEY_ESC..KEY_D` so udev tags the node `ID_INPUT_KEYBOARD` and Wine maps it to a keyboard, not a keypad |
| 0.8.4 | preview controls moved to free punctuation: `.` tab, `'` calibrate, `;` skeleton |

Commits: `f552986` (0.6.1 HUD), `eacad16` (0.6.0 side tab), `6077c17` (0.5.1),
`60a88c8` (crossing), `743de07` (0.5.0), `a9e63af` (optical flow),
`9625162` (pause/quit + motion guess), `3a717fa` (pause `\`), `e4428fb`
(two-hand/ghost/pad/no self-pause).

---

## 11. Where to continue

1. Drive a real game with the virtual keyboard and confirm the air notes land.
2. Tune `zones.top` / `zones.bottom` and `threshold` for the actual camera
   placement beside the iPad (`aircam calibrate`, or `'` in the preview).
3. If the camera is ever replaced with a 60 fps unit, re-check `camera.fps`,
   `tracking.max_width` and whether `hold_frames` can come down.
4. If a MediaPipe build with a GPU delegate appears, try `tracking.delegate =
   "gpu"` and re-measure inference.
5. If row keys are remapped, keep them off `/`, `\`, `.`, `'`, `;` and `m`, and
   off every segatools IR/slider binding.
