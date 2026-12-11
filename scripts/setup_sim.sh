#!/usr/bin/env bash
# Native macOS/Linux simulator setup. No system Eigen, ROS, or submodules needed.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null 2>&1; then
  echo "Install uv first: https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi

case "$(uname -s)" in
  Darwin)
    if [ "$(sysctl -in sysctl.proc_translated 2>/dev/null || true)" = "1" ]; then
      echo "Open a native Apple Silicon terminal (disable 'Open using Rosetta') and retry." >&2
      exit 1
    fi
    if ! xcrun --find clang++ >/dev/null 2>&1; then
      echo "Install Apple Command Line Tools with: xcode-select --install" >&2
      echo "Finish that installation, then run this script again." >&2
      exit 1
    fi
    ;;
  Linux)
    if ! command -v c++ >/dev/null 2>&1 && [ -z "${CXX:-}" ]; then
      echo "Install a C++ compiler first: sudo apt-get install build-essential" >&2
      exit 1
    fi
    ;;
  *)
    echo "This setup supports macOS and Linux." >&2
    exit 1
    ;;
esac

uv python install 3.10
if [ ! -x .venv/bin/python ]; then
  uv venv --python 3.10 .venv
fi
HEXFELLOW_HOST_ARCH="$(uname -m)" .venv/bin/python - <<'PY'
import os
import platform
import sys
if sys.version_info[:2] != (3, 10):
    raise SystemExit("Existing .venv is not Python 3.10. Rename it and rerun setup_sim.sh.")
if sys.platform == "darwin":
    if platform.machine() != os.environ["HEXFELLOW_HOST_ARCH"]:
        raise SystemExit("Existing .venv has the wrong CPU architecture. Rename it and rerun setup_sim.sh.")
PY

# Header-only Eigen comes from the same wheel prefix on Apple Silicon, Intel,
# and Linux. Build in the runtime env so editable library paths stay valid.
uv pip install --python .venv/bin/python \
  'setuptools>=68,<82' wheel 'pybind11>=2.11,<4' \
  'hpp-fcl==2.4.4' 'cmeel-eigen==3.4.1' \
  'cmeel-boost==1.83.0' 'eigenpy==3.5.1' 'numpy>=1.26,<2'
uv pip install --python .venv/bin/python --no-build-isolation -e '.[sim,dev]'
.venv/bin/python - <<'PY'
import qpsolvers
import hppfcl
import _hexfellow_collision_kernel
import mujoco
import pinocchio
print(f"Native imports OK: MuJoCo {mujoco.__version__}, Pinocchio {pinocchio.__version__}, HPP-FCL {hppfcl.__version__}")
PY
echo "Simulator environment ready. See README.md for the launch command."
