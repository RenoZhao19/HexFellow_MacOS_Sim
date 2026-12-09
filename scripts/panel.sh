#!/usr/bin/env bash
# Control panel: connection check, trajectory recording, leader teleoperation and compliance.
# Paths come from configs/local/panel.json; see docs/CONTROL_PANEL.md.
set -euo pipefail
repo_root="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$repo_root"
# The arms are on a local cable; a system proxy must not see their WebSockets.
export NO_PROXY='*' no_proxy='*'
exec .venv/bin/python -u scripts/preview_next_trajectories.py --serve "$@"
