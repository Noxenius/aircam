# aircam

Play CHUNITHM air notes with a webcam instead of an iPad.

A camera watches your hand and turns its height into one of six held keys. Point
it at yourself from the side, move your hand up and down, and the game sees an
ordinary keyboard. No iPad app, no network, no special hardware — just a webcam
and a Linux machine.

This is the camera-based sibling of
[Chunitroller](https://github.com/Noxenius/chunitroller), which does the same job
from the iPad's touchscreen.

> **A note on how this was built:** this was vibe-coded. I wrote most of it by
> prompting an AI assistant and then tuning things until the input felt right.
> It's a hobby project that works well enough for me, not a polished product —
> expect the occasional rough edge.

## How it feels to use

The preview window draws a horizontal line at your palm height and a small tile
for each key. When the line enters a tile, that key goes down; when it leaves,
the key comes up. There's no dwell time, hysteresis or release delay in the
default setup, so the press lands on the same frame as the movement.

A few details that turned out to matter in practice:

- A hand that stops in mid-air **keeps** its key. The landmark model tends to
  drop a perfectly still hand, so losing sight of it must not release the key.
- Going above the top row just stays in the top row. The bottom of the band is
  an untiled strip — that's where you lower your hand to let go.
- In two-hand mode only the higher hand plays. Otherwise a stray second hand
  would double every note.
- Fast movements are followed from the pixels when the model loses track, so a
  quick flick still lands on the row you were aiming for.
- Everything is reloaded from `config.toml` while the app runs, so you can tune
  it without restarting.

## Quick start (Ubuntu)

```bash
sudo apt install python3-venv libxcb-cursor0   # venv + Qt/xcb for the preview
./scripts/install-user-service.sh --no-service # venv + ~/.local/bin/aircam
sudo ./scripts/install-uinput-rule.sh           # once, grants /dev/uinput access
aircam doctor --probe                           # checks camera, model, keys, device
aircam run                                      # starts tracking
```

The hand model (~8 MB) downloads on first run. aircam starts **paused**, so a
restart can't type into whatever window happens to be focused — press `/` in the
preview to start playing. Press `\` (or `Esc`) to quit.

To have it come up with your desktop session:

```bash
./scripts/install-user-service.sh
systemctl --user enable --now aircam.service
```

## Preview controls

These keys are deliberately chosen from the letters segatools does *not* bind,
so a control can't accidentally fire mid-song:

| key | action |
| --- | --- |
| `/` | pause / resume output |
| `\` or `Esc` | quit |
| `.` | switch between front and side tabs |
| `,` | toggle simple air on the side tab |
| `'` | recalibrate the height band |
| `;` | show / hide the hand skeleton |
| `m` | swap left and right (two-hand mode) |

## The key bindings

The six rows map to the segatools air bindings, top to bottom. In segatools
`IR_0..IR_5` are `Z X C V B N`, and the rows follow Brokenithm's zone order
`4, 5, 2, 3, 0, 1`:

| row | key | segatools |
| --- | --- | --- |
| 1 (highest) | `b` | `IR_4` |
| 2 | `n` | `IR_5` |
| 3 | `c` | `IR_2` |
| 4 | `v` | `IR_3` |
| 5 | `z` | `IR_0` |
| 6 (lowest) | `x` | `IR_1` |

Change them in `~/.config/aircam/config.toml` (`zones.keys`), or just for one run:

```bash
aircam run --keys 1 2 3 4 5 6
aircam run --simple          # one key (space) for the whole band
```

Run `aircam keys` to look up key names, and `aircam test` to press each air key
once if you want to check the game sees them.

## Other ways to play

**Two-hand mode** gives each hand its own key, held while that hand is above a
threshold line:

```bash
aircam run --mode hands --left-key a --right-key b --threshold 0.5
```

`--mirror` (or `m` in the preview) swaps the hands if the camera sees them from
the other side. To make it the default, run `aircam init --mode hands`.

**The side tab** is for a camera beside you, where a hand is edge-on and the
hand-landmark model keeps losing it. It watches for movement in the frame
instead: whatever moves highest picks the row, and a hand that stops moving
holds its height. Press `.` in the preview or start with `aircam run --tab side`.

## Calibration

The default band covers 6% to 94% of the camera image. If your camera is low or
you sit far away, sweep your hand once:

```bash
aircam calibrate --seconds 5
```

Or press `'` in the preview and sweep from the highest row you can reach down
to the lowest. The result is saved to the config.

## Config and commands

`aircam init` creates `~/.config/aircam/config.toml`, and `aircam config show`
prints everything currently in effect. The settings you're most likely to touch
are `zones.keys`, `zones.mode`, `zones.top` / `zones.bottom`,
`tracking.smoothing`, `zones.hysteresis` and `zones.min_dwell_ms` (both make a
hand resting on a boundary less twitchy, at the cost of a little latency), and
`output.backend` (`uinput` by default, or `ydotool` / `dry-run`).

Saving the file, or running `systemctl --user reload aircam`, applies changes
straight away without reopening the camera.

| command | purpose |
| --- | --- |
| `aircam run` | track hands and hold keys |
| `aircam doctor` | check camera, model, uinput access and key names |
| `aircam doctor --probe` | also open the camera and keyboard and report what they really do |
| `aircam calibrate` | record the height band or two-hand threshold |
| `aircam test` | press each air key once |
| `aircam config show` | show the effective config |

Useful `run` flags include `--camera 1`, `--source clip.mp4`, `--no-preview`,
`--backend dry-run`, `--top 0.1 --bottom 0.9`, `--fps 60`, `--max-width 320` and
`--stats` (prints fps and frame-to-key latency once a second).

## If something's off

- **`/dev/uinput is not writable`** — run
  `sudo ./scripts/install-uinput-rule.sh` and log out and back in. Until then
  `aircam run --backend dry-run` still exercises the tracker and preview.
- **Keys reach the desktop but not the game** — some games only read keyboards
  that existed at launch. Start aircam first, or try the `ydotool` backend
  (`sudo apt install ydotool`, then run `ydotoold`). Under Wine, check that
  `udevadm info --query=property --name=/dev/input/eventN | grep ID_INPUT`
  prints `ID_INPUT_KEYBOARD=1`.
- **No camera found** — check `v4l2-ctl --list-devices`, make sure your user is
  in the `video` group, and pass `--camera N` if it isn't index 0.
- **Tracking is jittery or laggy** — raise `tracking.smoothing` for steadiness,
  or lower the capture size and `tracking.max_width` for speed. `--stats` tells
  you whether the camera or the inference is the bottleneck.
- **Left and right are swapped** — set `zones.mirror = true` or press `m`.
- **The preview window won't open** — on Wayland without XWayland there's no Qt
  plugin; use `aircam run --no-preview` or install `libxcb-cursor0`.

## Development

The code lives in `src/aircam`. To run the tests:

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest
```

The mapper, gates, key handling and engine are plain Python and are covered by
tests that need neither a camera nor a keyboard. `aircam run --source synthetic`
drives the whole pipeline without hardware.
