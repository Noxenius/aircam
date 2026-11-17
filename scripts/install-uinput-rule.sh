#!/usr/bin/env bash
#
# Gives the current user write access to /dev/uinput through a udev rule, so
# aircam can create its virtual keyboard without running as root.
#
# Usage:
#   sudo ./scripts/install-uinput-rule.sh
#
# The rule is re-applied on boot and after every kernel update.
#
set -euo pipefail

if [[ ${EUID} -ne 0 ]]; then
  echo "error: run this with sudo" >&2
  exit 1
fi

RULE=/etc/udev/rules.d/60-aircam-uinput.rules
TARGET_USER="${SUDO_USER:-${1:-}}"

if [[ -z ${TARGET_USER} ]]; then
  echo "error: cannot tell which user to grant access to; pass a username" >&2
  exit 1
fi

if ! id "${TARGET_USER}" >/dev/null 2>&1; then
  echo "error: no such user: ${TARGET_USER}" >&2
  exit 1
fi

modprobe uinput

cat >"${RULE}" <<EOF
# aircam: let ${TARGET_USER} create virtual keyboards on /dev/uinput
KERNEL=="uinput", SUBSYSTEM=="misc", MODE="0660", GROUP="input", TAG+="uaccess", TAG+="udev-acl"

# aircam: give the seat read access to the virtual keyboard's event node.
# Games and Wine/Proton enumerate /dev/input/event* and silently ignore devices
# they cannot open, so the node must be readable by the logged-in user.
SUBSYSTEM=="input", KERNEL=="event*", ATTRS{name}=="aircam virtual keyboard", MODE="0660", GROUP="input", TAG+="uaccess", TAG+="udev-acl"
EOF

# uaccess grants the logged-in seat access; the ACL below covers setups where
# uaccess is not applied (for example some remote or container sessions).
udevadm control --reload-rules
udevadm trigger --name-match=uinput
setfacl -m "u:${TARGET_USER}:rw" /dev/uinput
for node in /dev/input/event*; do
  [[ -e ${node} ]] || continue
  if [[ $(cat "/sys/class/input/$(basename "${node}")/device/name" 2>/dev/null) == "aircam virtual keyboard" ]]; then
    setfacl -m "u:${TARGET_USER}:r" "${node}"
  fi
done

echo "wrote ${RULE}"
echo "granted ${TARGET_USER} write access to /dev/uinput"
echo "log out and back in if the ACL is reset at the next boot."
