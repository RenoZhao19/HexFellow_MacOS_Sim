#!/usr/bin/env bash
# Control panel: connection check, trajectory recording, leader teleoperation and compliance.
# Paths come from configs/local/panel.json; see docs/CONTROL_PANEL.md.
set -euo pipefail
repo_root="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$repo_root"
if [[ ! -x .venv/bin/python ]]; then
  echo "Panel environment missing. Run: bash scripts/setup_panel.sh" >&2
  exit 1
fi
# The arms are on a local cable; a system proxy must not see their WebSockets.
export NO_PROXY='*' no_proxy='*'
exec .venv/bin/python -u scripts/preview_next_trajectories.py --serve "$@"
