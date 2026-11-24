"""Only the specific opted-in hosted macOS limitation may skip image tests."""
import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "calibration_render_conftest", Path(__file__).resolve().parents[1] / "conftest.py")
SUPPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SUPPORT)
CI = {"GITHUB_ACTIONS": "true", "RUNNER_OS": "macOS",
      "HEXFELLOW_CI_ALLOW_UNAVAILABLE_CGL": "1"}
UNAVAILABLE = {"ok": False, "error_type": "mujoco.cgl.cgl.CGLError",
               "message": "invalid pixel format",
               "traceback": "  cgl.CGLChoosePixelFormat(\nCGLError: invalid pixel format"}


@pytest.mark.parametrize("platform, env", [
    ("linux", CI), ("darwin", {}),
    ("darwin", {**CI, "GITHUB_ACTIONS": "false"}),
    ("darwin", {**CI, "RUNNER_OS": "Linux"}),
    ("darwin", {**CI, "HEXFELLOW_CI_ALLOW_UNAVAILABLE_CGL": "0"}),
])
def test_local_and_linux_runs_never_probe_or_skip(platform, env):
    def forbidden():
        pytest.fail("Only the explicitly opted-in hosted macOS job may probe")
    assert SUPPORT._cgl_skip_reason(platform, env, forbidden) is None


def test_working_hosted_cgl_runs_all_image_assertions():
    assert SUPPORT._cgl_skip_reason("darwin", CI, lambda: {"ok": True}) is None


def test_known_hosted_cgl_failure_has_precise_skip_reason():
    reason = SUPPORT._cgl_skip_reason("darwin", CI, lambda: UNAVAILABLE)
    assert "CGLChoosePixelFormat: invalid pixel format" in reason


@pytest.mark.parametrize("changes", [
    {"error_type": "RuntimeError"}, {"message": "invalid context"},
    {"traceback": "CGLCreateContext("},
])
def test_unknown_native_failure_is_not_skipped(changes):
    with pytest.raises(RuntimeError, match="Unexpected CGL capability probe failure"):
        SUPPORT._cgl_skip_reason("darwin", CI, lambda: {**UNAVAILABLE, **changes})


def test_crashed_probe_is_not_skipped():
    def failed():
        raise RuntimeError("probe crashed")
    with pytest.raises(RuntimeError, match="probe crashed"):
        SUPPORT._cgl_skip_reason("darwin", CI, failed)
