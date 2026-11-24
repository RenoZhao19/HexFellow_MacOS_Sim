"""Rendering capability checks for the explicitly opted-in hosted macOS job."""
import json
import os
import subprocess
import sys

import pytest


_CGL_PROBE = r'''
import json
import traceback
import mujoco

try:
    context = mujoco.GLContext(32, 32)
    context.make_current()
    context.free()
except Exception as error:
    print(json.dumps({"ok": False,
        "error_type": type(error).__module__ + "." + type(error).__name__,
        "message": str(error), "traceback": traceback.format_exc()}))
else:
    print(json.dumps({"ok": True}))
'''


def _probe_cgl():
    result = subprocess.run([sys.executable, "-c", _CGL_PROBE],
                            capture_output=True, text=True, timeout=20, check=True)
    return json.loads(result.stdout)


def _cgl_skip_reason(platform, environment, probe):
    # Do not mask rendering errors on a developer's Mac or in the Linux job.
    if not (platform == "darwin"
            and environment.get("GITHUB_ACTIONS") == "true"
            and environment.get("RUNNER_OS") == "macOS"
            and environment.get("HEXFELLOW_CI_ALLOW_UNAVAILABLE_CGL") == "1"):
        return None
    result = probe()
    if result.get("ok") is True:
        return None
    if (result.get("error_type") == "mujoco.cgl.cgl.CGLError"
            and result.get("message") == "invalid pixel format"
            and "CGLChoosePixelFormat(" in result.get("traceback", "")):
        return ("Hosted macOS runner cannot create MuJoCo's accelerated CGL "
                "pixel format (CGLChoosePixelFormat: invalid pixel format); "
                "this image-rendering check runs on Linux EGL and local Macs.")
    raise RuntimeError(f"Unexpected CGL capability probe failure: {result!r}")


@pytest.fixture(scope="session")
def offscreen_rendering():
    """Require rendering; allow only the recorded hosted-runner CGL limitation."""
    reason = _cgl_skip_reason(sys.platform, os.environ, _probe_cgl)
    if reason:
        pytest.skip(reason)
