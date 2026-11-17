# aircam

Play CHUNITHM air notes with your hand in front of a webcam.

> Picking this up later? [`docs/aircam-handoff.md`](docs/aircam-handoff.md)
> is the full reference: install/service/udev, CLI flags, every config default,
> the tracking pipeline, tuning knobs, measured performance and blockers.

The camera sits beside (or above) your iPad, looks sideways at you, and tracks
how high your hand is. Each of the six air rows becomes a held keyboard key, so
the game receives ordinary keyboard input - no iPad app, no network, no
special hardware.

```
        camera
          |
    hand  |  high  -> key for air row 1 (top)
     |    |
     |    |  mid   -> key for air row 3
     v    |
          |  low   -> key for air row 6 (bottom)
```

## What it does

* Tracks hands with MediaPipe's hand landmark model at camera frame rate.
* Two control schemes, chosen with `zones.mode`:
  * `rows` (default) splits the reachable height into six rows (the Brokenithm
    air zones) and holds the key of the row your hand is in.
  * `hands` is the dirtnithm scheme: one key per hand, held while that hand is
    above `zones.threshold`. Left and right are labelled by MediaPipe and can be
    swapped with `zones.mirror` (or `m` in the preview).
* In two-hand mode only the **highest** hand drives input. When both hands are
  above the line, the lower one is ignored and its key stays up, so a raised
  hand can never hold two notes at once. Rows mode works the same way: every
  hand is tracked and drawn, and the highest one picks the row. Height is the
  primary key, so a raised hand the model briefly drops as the two cross still
  keeps its row instead of handing it to the lower hand (`pick_hand`).
* **Never pauses itself.** Reaching above the top row clamps to the first row
  instead of dropping the key, so a hand that leaves the calibrated band upwards
  keeps holding the row it left from (`mapper.clamp`). The bottom of the band is
  different: `zones.dead_zone` is a strip with no tiles at all, so a hand there
  holds nothing and lowering the hand is how you release. Pausing is only ever
  the `/` key.
* **Holds a stopped hand.** A hand that rests at a height keeps its key.
  `zones.hold_ms` is `0` by default, which holds indefinitely: the landmark
  model drops a still hand, so silence must never release the key on its own.
  Only a new height, the bottom dead zone, pause or a reset releases it.
* **One tile at a time.** Only the highest row is ever held. Holding a top tile
  ignores the tiles below it, so a release delay on a lower row cannot keep a
  second note down, and a hand resting at the top keeps its row while the other
  hand moves underneath.
* **Survives fast movements.** A hand moving faster than
  `tracking.fast_motion` (per frame) bypasses smoothing so the key does not
  trail behind the hand, and a hand missed for a frame or two because of motion
  blur is carried forward for `tracking.hold_frames` frames before it is
  dropped. Motion wins over position: every missed frame advances the guess by
  the hand's last per-frame step again, so a hand that was still stays still and
  a hand that was flicking keeps flicking at the speed it had, which is what
  registers the air note it was reaching for. The key therefore stays at roughly
  the right place and is picked up again the moment the hand is detected.
* **Two tabs: front and side.** The front tab is the hand landmark path above.
  The side tab replaces hand detection with frame differencing, for a camera
  beside the player where a hand is edge-on and the landmark model keeps losing
  it: anything that moves in front of the camera counts as input, the highest
  region picks the row, and a region that stops moving keeps its height held
  for `side.hold_frames` frames, so resting a hand at a height holds the key.
  Each region is held on its own, so a still hand at the top keeps its row
  while the other hand keeps moving below it. `.` in the preview switches
  tabs (or start on it with `--tab side`).
  The two tabs are independent: the side tab has its own frame history, blobs
  and mapper, and the front detection is untouched while it is showing.
* **Both hands stay registered when they cross.** MediaPipe labels handedness
  per frame, and when two hands cross heights the labels can swap, which would
  hand one hand's tracked history to the other and lose whichever hand was
  being followed. Identity is settled by image x before any per-hand state is
  updated, so the left hand stays the left hand through the crossing. A hand
  that current-frame flow is following also competes on height with a fresh
  detection, so a raised hand the model briefly drops keeps the row above a
  lower hand instead of snapping back to it.
* **Observed motion beats prediction.** When the landmark model drops a hand,
  `tracking.motion` (default on) runs sparse optical flow on a small patch
  seeded by that hand's last detected palm. It reports what the pixels actually
  did this frame, including a confident zero, so a flick keeps being followed
  through the miss and a hand that stopped stops being predicted forward. Flow
  is only ever seeded by a real detection, never acquired from the frame, so a
  moving chair or sleeve cannot become a hand. A tracked hand outranks a blind
  prediction when picking the input, and competes on height with a fresh
  detection, since flow is an observation of that hand rather than a guess.
* **Idle hands stay registered.** A hand that was still when it was lost is
  held for `tracking.still_hold_frames` (default `12`, about half a second at
  25 fps), much longer than a moving hand. An idle hand resting low or at the
  edge of the frame is exactly the one the detector keeps losing, and freezing
  it cannot be wrong, so it no longer blinks in and out while resting there.
* **Only real hands drive input.** A detection is flagged weak when it has
  fewer than `tracking.min_joints` (default `0.5`, i.e. 11 of 21) confidently
  present joints, which is what a chair edge or a sleeve reported as a hand
  looks like. Weak detections are still drawn, but they lose to a solid hand
  when picking the input, so a hand-shaped object cannot steal the row.
* **Always drawn.** When nothing is detected the preview still draws the last
  known hand position (ringed, dimmed) for `tracking.ghost_frames` frames, so a
  hand is visible on screen at all times instead of the overlay going blank.
* **Finds a hand held close to the camera.** A hand filling the frame is
  cropped by it and the palm detector needs margin, so a miss is retried with a
  replicated border (`tracking.pad`). The border is removed from the landmark
  coordinates before they are used.
* **Latency first.** Only the hand's height is used: the key changes on the same
  frame the hand line crosses a tile. There is no hysteresis, dwell time or
  release delay in the default path - those exist as opt-in knobs
  (`zones.hysteresis`, `zones.min_dwell_ms`, `zones.release_delay_ms`) for a
  steadier but slower feel. Accuracy of the skeleton, the frame size and the
  colour conversion are all sacrificed for rate. A hand that stops in the air
  keeps its key indefinitely (`zones.hold_ms = 0`), and the untiled strip at the
  bottom of the band (`zones.dead_zone`) holds nothing at all, so lowering the
  hand out of the play area is how you release.
* **Works from a sideways camera.** A hand seen edge-on is what the landmark
  model is worst at, so when a pass finds nothing the frame is retried turned 90
  and 270 degrees. The orientation that worked is remembered, so a player who
  stays sideways pays for one pass per frame, not three. `tracking.rotate` turns
  every frame for a camera mounted on its side.
* Sends input through `/dev/uinput`, which works on Ubuntu's Wayland and X11
  sessions and is seen by games and Wine/Proton as a normal keyboard. The
  device presents itself as a USB keyboard (`BUS_USB`) with `EV_REP` so clients
  that probe capabilities accept it.
* Keeps latency low: capture runs on a background thread that only keeps the
  newest frame, a 320x240 capture feeds a 320-wide inference input, key
  transitions are written as a single batched report, and the preview redraws at
  its own rate while the input loop keeps running at full speed.
* Shows a preview window with a tile per keybind, the horizontal hand-height
  line, the live hand skeleton and the keys currently held. Every detected hand
  is drawn, including one held over from a brief miss or one too small to trust
  for input (marked with an extra ring). The preview is optional
  (`--no-preview`), and the skeleton can be toggled with `o`.
* Reopens the camera when the stream drops, and reloads `config.toml` while
  running (`systemctl --user reload aircam`, or just save the file).

```
   left key held              right key held
  <----------- threshold line ----------->
        left hand                    right hand
          up                            down
```

## Quick start (Ubuntu)

```bash
sudo apt install python3-venv libxcb-cursor0   # venv + Qt/xcb for the preview
./scripts/install-user-service.sh --no-service   # venv + ~/.local/bin/aircam
sudo ./scripts/install-uinput-rule.sh            # once, grants /dev/uinput access
aircam doctor --probe                            # checks camera, model, keys, device node
aircam run                                       # starts tracking
```

`aircam` downloads the ~8 MB hand model on first run. Press `\` (or `Esc`) in the
preview to quit, `/` to pause output, `.` to switch between the front and side
tabs, `'` to recalibrate the height band and `;` to toggle the skeleton. In
two-hand mode `m` flips left and right. Every control is deliberately off the
keys chunithm binds, so none of them can fire mid-song (see
[Preview controls](#preview-controls)).

To start it with your desktop session:

```bash
./scripts/install-user-service.sh
systemctl --user enable --now aircam.service
```

## Default keys

The six rows map to the segatools air bindings, top to bottom. In segatools
`IR_0..IR_5` are `Z X C V B N` (`IR_6 = M` is unused), and the rows are wired in
Brokenithm's zone order `4, 5, 2, 3, 0, 1`:

| row | key | segatools |
| --- | --- | --- |
| 1 (highest) | `b` | `IR_4` |
| 2 | `n` | `IR_5` |
| 3 | `c` | `IR_2` |
| 4 | `v` | `IR_3` |
| 5 | `z` | `IR_0` |
| 6 (lowest) | `x` | `IR_1` |

Change them in `~/.config/aircam/config.toml` (`zones.keys`) or per run:

```bash
aircam run --keys 1 2 3 4 5 6
aircam run --simple          # one key (space) for the whole band
```

If you use a different chuniio key configuration, match it with `aircam keys`
to look up names and `aircam test` to check the game sees the presses.

## Preview controls

The preview reacts to a handful of keys. They are deliberately chosen from the
letters segatools does **not** bind, because the virtual keyboard types into the
focused window and a control that is also a game key would fire mid-song:

| key | action |
| --- | --- |
| `/` | pause / resume output |
| `\` or `Esc` | quit |
| `.` | switch front / side tab |
| `'` | recalibrate the height band |
| `;` | toggle the skeleton |
| `m` | swap left/right (two-hand mode) |

segatools' backflow config takes `z x c v b n` for `IR_0..IR_5` and
`a s d f g h j k l q w e r t y u` for the 32 slider cells, so **every letter is
bound** and the controls live in the free punctuation keys. `q` used to quit
aircam and is a slider cell, so it no longer does. `tests/test_engine.py::test_no_preview_control_is_a_chunithm_binding`
guards the rule.

The preview reads keys through `cv2.waitKey(1) & 0xFF`, so only printable ASCII
and `Esc` ever reach it — arrow keys, function keys and the keypad cannot be
used as controls even though the game leaves them free.

## Height line and tiles

Only one number matters: the hand's height. The preview draws a horizontal line
through the palm and one tile per keybind on the right edge. The moment that
line crosses into a tile, that tile's key goes down; the moment it leaves, the
key goes up. There is no dwell time, no hysteresis and no release delay in the
default path, so the press lands on the same frame as the crossing.

The skeleton is decoration for setting up: `o` toggles it, and it is skipped
entirely when the preview is off, because only the palm height feeds the input.

## Two-hand mode

This is the dirtnithm scheme, kept alongside the six-row mode. Each hand owns
one key and holds it while the hand is above the threshold line:

```bash
aircam run --mode hands --left-key a --right-key b --threshold 0.5
```

`--mirror` swaps the hands when the camera sees them from the other side. In the
preview, `m` toggles it live. To make it the default:

```bash
aircam init --mode hands        # writes num_hands = 2 and mode = "hands"
```

Only the highest hand is used: if both hands are above the line, the higher one
owns the key and the lower hand's key is released. That matches how air notes are
played one at a time and stops a stray second hand from doubling every note.

The threshold is calibrated the same way as the row band: sweep one hand from
above to below the line (`aircam calibrate`, or `i` in the preview) and the
midpoint of the sweep is stored. `zones.hysteresis` gives the line a sticky band
so a hand resting on it does not flicker, and `zones.release_delay_ms` keeps the
key held for a moment after the hand drops.

## Calibration

The default band covers 6% to 94% of the camera image. If your camera is low or
you sit far away, sweep your hand once:

```bash
aircam calibrate --seconds 5
```

or press `i` in the preview and sweep your hand from the highest row you can
reach to the lowest. The band is saved to the config.

## Configuration

`aircam init` writes `~/.config/aircam/config.toml`; `aircam config show` prints
the effective values. The interesting knobs:

| section | key | meaning |
| --- | --- | --- |
| `camera` | `index` / `source` | `/dev/videoN` index, a device path or a video file |
| `camera` | `width` / `height` / `fps` | requested capture mode; the driver may cap it |
| `camera` | `fourcc` | pixel format, `MJPG` by default (many webcams only do 60 fps in MJPG) |
| `camera` | `buffer_size` | driver buffer depth; `1` keeps latency minimal |
| `camera` | `threaded` | grab on a background thread and always use the newest frame |
| `camera` | `flip_vertical` | mirror the image if your camera is mounted upside down |
| `camera` | `reconnect_attempts` / `reconnect_delay` | retries after a dropped stream |
| `tracking` | `hand` | `any`, `left` or `right` |
| `tracking` | `smoothing` | 0 = raw, 0.9 = very smooth |
| `tracking` | `fast_motion` | per-frame move that skips smoothing (`0` = always smooth) |
| `tracking` | `hold_frames` | frames to guess a missed hand forward along its motion (`0` = never) |
| `tracking` | `still_hold_frames` | frames to hold an idle hand the detector lost (default `12`) |
| `tracking` | `ghost_frames` | frames the last known hand stays drawn after input gives up |
| `tracking` | `pad` | border fraction added when a close hand is missed (`0` = off) |
| `tracking` | `min_joints` | fraction of the 21 joints a detection needs to be trusted (`0` = off) |
| `tracking` | `motion` | follow a missed hand by local optical flow around its last palm |
| `tracking` | `num_hands` | hands to detect; two-hand mode needs 2 |
| `tracking` | `max_width` | downscale frames to this width before inference (`0` = off) |
| `tracking` | `delegate` | `cpu` (default) or `gpu` when the MediaPipe build ships one |
| `tracking` | `rotate` | `0`, `90`, `180`, `270`: turn every frame (camera on its side) |
| `tracking` | `sideways` | retry a missed hand turned 90/270 (`true` by default) |
| `zones` | `mode` | `rows` (six zones) or `hands` (threshold gates) |
| `zones` | `top` / `bottom` | the band in image fractions |
| `zones` | `keys` | one key per row, top first |
| `zones` | `left_key` / `right_key` | keys for the two-hand mode |
| `zones` | `threshold` | press line for the two-hand mode |
| `zones` | `mirror` | swap the left and right hand |
| `side` | `enabled` | start on the side tab instead of the front one |
| `side` | `threshold` | per-pixel difference that counts as movement (grey levels) |
| `side` | `min_area` | smallest moving blob worth reporting, as a frame fraction |
| `side` | `blur` | odd blur kernel applied before differencing (`0` = off) |
| `side` | `dilate` | dilation passes, so a thin moving edge becomes one blob |
| `side` | `hold_frames` | frames a stopped blob keeps its height held |
| `zones` | `hysteresis` | sticky band around a boundary (`0` = press on the crossing frame) |
| `zones` | `min_dwell_ms` | how long a new row must persist (`0` = instant) |
| `zones` | `release_delay_ms` | how long a left row stays held after the hand leaves the band (`0` = release instantly) |
| `zones` | `dead_zone` | untiled strip at the bottom of the band; a hand there holds nothing |
| `zones` | `hold_ms` | how long a stopped hand keeps its key (`0` = indefinitely) |
| `output` | `backend` | `uinput` (default), `ydotool` or `dry-run` |
| `output` | `phys` | Phys string reported by the virtual device (best effort) |
| `ui` | `preview` | show the preview window |
| `ui` | `preview_fps` | redraw rate for the preview (`0` = every frame) |
| `ui` | `stats` | print fps, inference time and frame-to-key latency each second |

The file is reloaded while running: saving it, or `systemctl --user reload
aircam`, applies new keys, thresholds and smoothing without reopening the
camera.

The default path is deliberately undebounced: the key changes on the frame the
hand line enters a tile. If a hand resting exactly on a boundary rattles keys,
raise `zones.hysteresis` (in row fractions) and `zones.min_dwell_ms` - each one
buys steadiness with added latency.

## Commands

| command | purpose |
| --- | --- |
| `aircam run` | track and hold keys (the default command) |
| `aircam doctor` | check camera, model, uinput access and key names |
| `aircam doctor --probe` | also open the camera and the keyboard once and report what they really do |
| `aircam calibrate` | record the height band or two-hand threshold |
| `aircam test` | press each air key once |
| `aircam keys` | list key names, or `--name dot` for one code |
| `aircam download-model` | fetch the MediaPipe hand model |
| `aircam config show` / `save` | inspect or write the config |
| `aircam init` | write a default config file (`--mode hands` for two-hand) |

Useful `run` flags: `--camera 1`, `--source clip.mp4`, `--backend dry-run`,
`--no-preview`, `--top 0.1 --bottom 0.9`, `--keys a s d f g h`,
`--mode hands --left-key a --right-key b --threshold 0.5 --mirror`,
`--tab side`.

Latency and rate flags:

| flag | effect |
| --- | --- |
| `--fps 60` | requested capture rate (the driver may cap it lower) |
| `--width` / `--height` | requested capture size |
| `--fourcc MJPG` | capture pixel format |
| `--max-width 320` | downscale before inference; lower is faster, less accurate |
| `--gpu` / `--cpu` | choose the inference delegate |
| `--smoothing 0.15` | lower is snappier, higher is steadier |
| `--fast-motion 0.05` | per-frame move that skips smoothing, so a fast sweep keeps up |
| `--hold-frames 3` | frames a missed hand is guessed forward along its motion |
| `--still-hold-frames 12` | frames a missed idle hand is held at its last position |
| `--pad 0.18` | border fraction added when a close hand is missed (`0` = off) |
| `--min-joints 0.5` | fraction of the 21 joints a detection needs to be trusted |
| `--no-motion` | predict a missed hand from its last step instead of optical flow |
| `--rotate 90` | turn every frame, for a camera mounted on its side |
| `--sideways` / `--no-sideways` | retry a missed hand turned 90/270, or single-pass only |
| `--stats` | print fps, inference ms and frame-to-key ms every second |
| `--tab front\|side` | start on the hand landmark tab or the movement tab |

`aircam doctor --probe` opens the camera for a second and prints the mode and
rate it actually delivers, plus the virtual keyboard's `/dev/input/eventN` node
and whether your user can read it. That last check matters: games and
Wine/Proton enumerate `/dev/input/event*` and silently skip devices they cannot
open, so an unreadable node looks like "the game ignores my keys".

## Troubleshooting

**`/dev/uinput is not writable`** - run
`sudo ./scripts/install-uinput-rule.sh`, then log out and back in. Until then
`aircam run --backend dry-run` still exercises the tracker and preview.

**`keyboard readable` fails in `aircam doctor --probe`** - the virtual keyboard
was created but its `/dev/input/eventN` node has no ACL for your user. Re-run
`sudo ./scripts/install-uinput-rule.sh` (it now also covers the event node) and
log in again. Games cannot open a node they lack read access to.

**No camera found** - `v4l2-ctl --list-devices` lists cameras. Make sure your
user is in the `video` group, and pass `--camera N` if the index is not 0.

**Keys reach the desktop but not the game** - some games only read keyboards
that existed at launch, or ignore synthetic devices. Start `aircam` first, or
use the `ydotool` backend (`sudo apt install ydotool`, run `ydotoold`).

Under Wine, check that udev tagged the virtual keyboard as a keyboard:

```bash
udevadm info --query=property --name=/dev/input/eventN | grep ID_INPUT
```

It must print `ID_INPUT_KEYBOARD=1`. Without that tag libinput ignores the node
and Wine's winebus exposes it as a HID keypad, so `GetAsyncKeyState` in the
game's `chuniio` never sees the keys even though `evtest` and `xev` do. aircam
advertises the whole `KEY_ESC..KEY_D` block for exactly this reason; if the tag
is missing, you are running a build older than 0.8.3.

**Tracking is jittery** - raise `tracking.smoothing`, raise
`zones.hysteresis`, raise `zones.min_dwell_ms`, or calibrate. **Tracking is
laggy** - lower `camera.width`/`height`, lower `tracking.max_width`, set
`tracking.num_hands = 1` (or 2 in two-hand mode, never more), or run
`aircam run --stats` to see whether the camera or the inference is the limit.

**A fast hand loses its key for a moment** - the hand is blurred and the model
misses it for a frame or two. `tracking.hold_frames` (default `3`) keeps the key
at roughly the right height, advancing the guess by the hand's last per-frame
step on every missed frame so a flick still registers, and
`tracking.fast_motion` (default `0.05`) skips smoothing on a fast sweep so the
key does not trail the hand. Raise either if it still stutters; set
`hold_frames = 0` to release the instant the hand disappears.

**The hand vanishes from the preview** - it should not: the last known position
is drawn (ringed) for `tracking.ghost_frames` frames after the input path gives
up. If a hand held right up against the lens is still missed, raise
`tracking.pad` so the retry pass gets more margin around the frame.

**The key drops when the hand goes above or below the band** - it should not:
`mapper.clamp` pins a hand outside the calibrated band to the nearest row. If
you want the old drop-out behaviour set `clamp = false` on the mapper, but the
engine has no knob for that on purpose - reaching past the top row is a normal
air gesture.

**The frame rate is below the requested `camera.fps`** - most webcams cap at
30 fps and many deliver less in practice. `aircam doctor --probe` prints the
measured rate; if it is far below the driver's number, close other programs
holding the camera and prefer `fourcc = "MJPG"`.

**The camera disconnects mid-run** - `aircam` reopens it
`camera.reconnect_attempts` times, `camera.reconnect_delay` seconds apart. Set
`reconnect_attempts = 0` to exit on the first drop instead.

**Left and right are swapped** - set `zones.mirror = true` (or press `m` in the
preview). This is common with a mirrored camera or a camera behind you.

**The hand is not detected from the side** - `tracking.sideways` is on by
default and retries a missed hand turned 90/270 degrees, which is what makes an
edge-on hand visible. If it still misses, set `tracking.rotate = 90` (or `270`)
so every frame reaches the model upright, and lower
`tracking.min_detection_confidence` to `0.3`. `aircam run --stats` shows whether
the retries are running: inference time roughly triples on frames where nothing
is found.

**The preview pauses itself when the hand reaches a row** - it no longer can:
the virtual keyboard types into the focused window (usually the preview), so a
row key that is also a preview control would trigger it. The engine ignores its
own air keys when reading preview controls, and every shipped control is off the
keys chunithm binds. If you remap a row onto `i`, `o` or `m`, those are filtered
too.

**The preview window has a toolbar** - it does not: the window is created with
`WINDOW_GUI_NORMAL`, which drops the pan/zoom/save buttons and the status bar.

**Preview window does not open** - on Wayland without XWayland there is no Qt
platform plugin; run `aircam run --no-preview`, or install
`libxcb-cursor0` so the bundled Qt can use xcb.

## Development

The package lives in `src/aircam` (src layout); `pyproject.toml` puts `src` on
the path for pytest, so no install is needed to run the tests.

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest
```

On a fresh Ubuntu, `python3 -m venv` needs `sudo apt install python3-venv` (and
`python3-pip`); the installer script checks for this and tells you what to run.

The zone mapper, the two-hand gates, key mapping and engine are pure Python and
covered by tests that need neither a camera nor a keyboard. `aircam run --source
synthetic` drives the whole pipeline without hardware.
