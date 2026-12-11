#!/usr/bin/env bash
# Install the local control panel. This never connects to or commands a robot.
set -euo pipefail
repo_root="$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$repo_root"

deployment=""
check_only=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --deployment)
      if [ "$#" -lt 2 ] || [[ ! "$2" =~ ^[a-zA-Z0-9_-]+$ ]]; then
        echo "--deployment needs a name from deployments/, for example eecs206a." >&2
        exit 2
      fi
      deployment="$2"
      shift 2
      ;;
    --check) check_only=1; shift ;;
    -h|--help)
      cat <<'HELP'
Usage: bash scripts/setup_panel.sh [--deployment eecs206a]
       bash scripts/setup_panel.sh --check

Install the panel environment and optionally copy a named robot's deployment
bundle. Existing local settings, calibration and model files are never replaced.
--check only checks local imports, paths and the checkpoint contract; it does not
install packages, copy files, contact the robot or certify physical accuracy.
HELP
      exit 0
      ;;
    *) echo "Unknown option: $1. Use --help." >&2; exit 2 ;;
  esac
done
if [ "$check_only" -eq 1 ]; then
  if [ -n "$deployment" ]; then
    echo "Use --check on its own: checking does not install a deployment." >&2
    exit 2
  fi
  if [ ! -x .venv/bin/python ]; then
    echo "Missing .venv. Run: bash scripts/setup_panel.sh --deployment eecs206a" >&2
    exit 1
  fi
  exec .venv/bin/python scripts/panel_setup.py --check
fi
if [ -n "$deployment" ] && [ ! -d "deployments/$deployment" ]; then
  echo "Unknown deployment: $deployment" >&2
  exit 2
fi
if ! command -v uv >/dev/null 2>&1; then
  echo "Install uv first: https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi
case "$(uname -s)" in
  Darwin)
    if [ "$(uname -m)" != arm64 ] || [ "$(sysctl -in sysctl.proc_translated 2>/dev/null || true)" = 1 ]; then
      echo "The pinned panel environment requires a native Apple Silicon terminal." >&2
      exit 1
    fi
    if [ "$(sw_vers -productVersion | cut -d. -f1)" -lt 14 ]; then
      echo "The pinned Torch wheel requires macOS 14 or newer." >&2
      exit 1
    fi
    ;;
  Linux) ;;
  *) echo "Panel setup supports macOS and Linux environments." >&2; exit 1 ;;
esac

# Avoid rebuilding the native collision extension on every setup invocation.
# A copied venv or an editable install pointing at another checkout fails this
# check and is repaired by the existing native simulator setup.
if [ -x .venv/bin/python ] && .venv/bin/python scripts/panel_setup.py --native-check; then
  echo "Reusing the native environment in this checkout."
else
  bash scripts/setup_sim.sh
fi

# uv reads dependencies directly from pyproject.toml, without rebuilding the
# already installed editable project. The CPU backend avoids Linux CUDA packages.
# Keep this array nonempty: macOS Bash 3 treats an empty array as unset under -u.
install_command=(uv pip install --python .venv/bin/python -r pyproject.toml
  --extra sim --extra dev --extra hardware --extra leader --extra panel)
if [ "$(uname -s)" = Linux ]; then
  install_command+=(--torch-backend cpu)
fi
"${install_command[@]}"
if [ -n "$deployment" ]; then
  .venv/bin/python scripts/panel_setup.py --deployment "$deployment"
fi
.venv/bin/python scripts/panel_setup.py --check
echo "Start the panel: bash scripts/panel.sh"
