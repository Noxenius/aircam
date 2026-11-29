# aircam

The webcam side of a CHUNITHM air-note controller.

A camera watches your hand and turns its height into one of six held keys. Point
it at yourself from the side, move your hand up and down, and the game sees an
ordinary keyboard. No iPad app, no network, no special hardware — just a webcam
and a Linux machine.

Its companion is [Chunitroller](https://github.com/Noxenius/chunitroller): the
same six air rows, played on an iPad instead of with a webcam.

> **Heads up:** this was vibe-coded. I wrote most of it by prompting an AI
> assistant and then tweaking it until it worked. It's a hobby project, so
> expect the odd rough edge — but it plays.

## What it talks to

There's no network and no server to run — the game just sees a keyboard. The
rows are the same ones Chunitroller sends, top to bottom
([see the bindings](#the-key-bindings)).

## How it feels to use

The preview draws a line at your palm height and a tile for each key. When the
line enters a tile the key goes down; when it leaves, the key comes up. A hand
that stops in mid-air keeps its key, and lowering it into the strip below the
lowest row releases it. Above the top row, you just stay in the top row.

Config changes are picked up while the app runs, so you can tune it without
restarting.

## Quick start (Ubuntu)

```bash
sudo apt install python3-venv libxcb-cursor0   # venv + Qt/xcb for the preview
./scripts/install-user-service.sh --no-service # venv + ~/.local/bin/aircam
sudo ./scripts/install-uinput-rule.sh           # once, grants /dev/uinput access
aircam doctor --probe                           # checks camera, model, keys, device
aircam run                                      # starts tracking
```

The hand model (~8 MB) downloads on first run. aircam starts paused; press `/`
in the preview to play, and `\` (or `Esc`) to quit.

To have it come up with your desktop session:

```bash
./scripts/install-user-service.sh
systemctl --user enable --now aircam.service
```

## Preview controls

The preview reacts to a few keys:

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

The six rows map to segatools' air bindings, top to bottom:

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

`aircam keys` lists key names and `aircam test` presses each air key once.

## Other ways to play

**Two-hand mode** gives each hand its own key, held while that hand is above a
threshold line:

```bash
aircam run --mode hands --left-key a --right-key b --threshold 0.5
```

`--mirror` (or `m` in the preview) swaps the hands if the camera sees them from
the other side. To make it the default, run `aircam init --mode hands`.

**The side tab** watches for movement instead of hand landmarks, which works
better with a camera beside you. Whatever moves highest picks the row. Press
`.` in the preview or start with `aircam run --tab side`.

## Calibration

The default band covers 6% to 94% of the camera image. If your camera is low or
you sit far away, sweep your hand once:

```bash
aircam calibrate --seconds 5
```

Or press `'` in the preview and sweep from the highest row you can reach down
to the lowest. The result is saved to the config.

## Config and commands

`aircam init` creates `~/.config/aircam/config.toml` and `aircam config show`
prints the effective settings. Common ones are `zones.keys`, `zones.mode`,
`zones.top` / `zones.bottom`, `tracking.smoothing`, `zones.hysteresis`,
`zones.min_dwell_ms` and `output.backend` (`uinput`, `ydotool` or `dry-run`).

Saving the file, or running `systemctl --user reload aircam`, applies changes
straight away without reopening the camera.

| command | purpose |
| --- | --- |
| `aircam run` | track hands and hold keys |
| `aircam doctor` | check camera, model, uinput access and key names |
| `aircam doctor --probe` | also open the camera and keyboard and check them |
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
