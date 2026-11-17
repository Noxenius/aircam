#!/usr/bin/env bash
#
# Installs aircam into a private virtualenv and registers a systemd --user
# service, so the controller starts with your desktop session.
#
# Usage:
#   ./scripts/install-user-service.sh [--no-service]
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${AIRCAM_VENV:-$HOME/.local/share/aircam/venv}"
BIN="$HOME/.local/bin"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
WITH_SERVICE=1

for arg in "$@"; do
  case "$arg" in
    --no-service) WITH_SERVICE=0 ;;
    -h|--help)
      sed -n '2,9p' "$0"
      exit 0
      ;;
    *)
      echo "unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

echo "installing aircam into $VENV"
if ! python3 -c "import venv" >/dev/null 2>&1; then
  echo "error: python3-venv is missing. Install it with:" >&2
  echo "  sudo apt install python3-venv" >&2
  exit 1
fi
if ! python3 -m venv --without-pip "$VENV" 2>/dev/null; then
  echo "error: cannot create a virtualenv in $VENV." >&2
  echo "On Ubuntu install the venv module first: sudo apt install python3-venv" >&2
  exit 1
fi
if ! "$VENV/bin/python" -c "import pip" >/dev/null 2>&1; then
  curl -sS https://bootstrap.pypa.io/get-pip.py -o "$VENV/get-pip.py"
  "$VENV/bin/python" "$VENV/get-pip.py" -q
  rm -f "$VENV/get-pip.py"
fi
"$VENV/bin/python" -m pip install --quiet --upgrade pip
"$VENV/bin/python" -m pip install --quiet "$ROOT"

mkdir -p "$BIN"
ln -sf "$VENV/bin/aircam" "$BIN/aircam"
echo "linked $BIN/aircam"

if [[ ! -f ${XDG_CONFIG_HOME:-$HOME/.config}/aircam/config.toml ]]; then
  "$BIN/aircam" init
fi

if [[ $WITH_SERVICE -eq 1 ]]; then
  mkdir -p "$UNIT_DIR"
  cat >"$UNIT_DIR/aircam.service" <<EOF
[Unit]
Description=aircam webcam air controller
After=graphical-session.target
PartOf=graphical-session.target

[Service]
Type=simple
ExecStart=$BIN/aircam run
# Reload keys and thresholds from config.toml without dropping the camera.
ExecReload=/bin/kill -HUP \$MAINPID
Restart=on-failure
RestartSec=2
# Inherit the session's display so the preview window can open.
PassEnvironment=DISPLAY WAYLAND_DISPLAY XDG_RUNTIME_DIR XAUTHORITY DBUS_SESSION_BUS_ADDRESS

[Install]
WantedBy=graphical-session.target
EOF
  systemctl --user daemon-reload
  echo "wrote $UNIT_DIR/aircam.service"
  echo "enable it with: systemctl --user enable --now aircam.service"
fi

echo
echo "next steps:"
echo "  1. sudo $ROOT/scripts/install-uinput-rule.sh"
echo "  2. $BIN/aircam doctor"
echo "  3. $BIN/aircam run"
