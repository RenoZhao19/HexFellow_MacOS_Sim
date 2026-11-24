"""Check backend selection before native imports or camera process creation."""

from dataclasses import replace
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from hexfellow_deploy import calibration, platform_support
from hexfellow_deploy.robotics.camera import worker


def camera_config(**changes):
    return replace(worker.CameraWorkerConfig(
        scene_path="unused.xml", calibration_path="unused.json", quality="preview",
        mode="pinhole", backend="auto", render_device="auto",
    ), **changes)


@pytest.mark.parametrize("platform, expected", [("darwin", "cgl"), ("linux", "egl")])
def test_offscreen_defaults_are_platform_native_without_mutating_parent(monkeypatch, platform, expected):
    monkeypatch.setattr(platform_support.sys, "platform", platform)
    environment = {}
    previous = dict(os.environ)
    assert platform_support.configure_mujoco_gl(environment) == expected
    assert environment == {"MUJOCO_GL": expected}
    assert dict(os.environ) == previous


@pytest.mark.parametrize("platform, backend", [("darwin", "glfw"), ("linux", "osmesa")])
def test_explicit_supported_backend_is_preserved(monkeypatch, platform, backend):
    monkeypatch.setattr(platform_support.sys, "platform", platform)
    environment = {"MUJOCO_GL": backend}
    assert platform_support.configure_mujoco_gl(environment) == backend
    assert environment == {"MUJOCO_GL": backend}


@pytest.mark.parametrize("variable, value", [
    ("MUJOCO_GL", "egl"), ("MUJOCO_GL", "osmesa"), ("PYOPENGL_PLATFORM", "egl"),
])
def test_linux_environment_on_macos_has_actionable_error_before_mutation(monkeypatch, variable, value):
    monkeypatch.setattr(platform_support.sys, "platform", "darwin")
    environment = {variable: value}
    with pytest.raises(ValueError, match="[Uu]nset"):
        platform_support.configure_mujoco_gl(environment)
    assert environment == {variable: value}


def test_macos_worker_removes_inherited_linux_gl_dispatch(monkeypatch):
    monkeypatch.setattr(worker.sys, "platform", "darwin")
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setenv("PYOPENGL_PLATFORM", "egl")
    monkeypatch.setenv("MUJOCO_EGL_DEVICE_ID", "2")
    worker._configure_gl(camera_config())
    assert os.environ["MUJOCO_GL"] == "cgl"
    assert "PYOPENGL_PLATFORM" not in os.environ
    assert "MUJOCO_EGL_DEVICE_ID" not in os.environ


@pytest.mark.parametrize("changes", [
    {"render_device": "nvidia"}, {"render_device": "cpu"}, {"egl_device_id": 0},
])
def test_macos_rejects_linux_device_selection_before_allocating_process(monkeypatch, changes):
    monkeypatch.setattr(worker.sys, "platform", "darwin")

    def unexpected_context(*args):
        pytest.fail("Invalid device request must not start or allocate a process")

    monkeypatch.setattr(worker.multiprocessing, "get_context", unexpected_context)
    with pytest.raises(worker.CameraWorkerError, match="render_device='auto'"):
        worker.CameraRenderWorker(camera_config(**changes))
    with pytest.raises(worker.CameraWorkerError, match="render_device='auto'"):
        worker.start_camera_render_worker(camera_config(**changes))


@pytest.mark.parametrize("device, expected", [("auto", "egl"), ("cpu", "osmesa")])
def test_linux_worker_retains_device_selection(monkeypatch, device, expected):
    monkeypatch.setattr(worker.sys, "platform", "linux")
    monkeypatch.setenv("MUJOCO_GL", "glfw")
    monkeypatch.setenv("PYOPENGL_PLATFORM", "glx")
    worker._configure_gl(camera_config(render_device=device))
    assert os.environ["MUJOCO_GL"] == expected
    assert os.environ["PYOPENGL_PLATFORM"] == expected


def test_calibration_subprocess_gets_native_macos_backend(monkeypatch):
    monkeypatch.setattr(platform_support.sys, "platform", "darwin")
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    monkeypatch.delenv("PYOPENGL_PLATFORM", raising=False)
    command, environment = calibration.build_command("head", "fit", ["--help"])
    assert command[-1] == "--help"
    assert environment["MUJOCO_GL"] == "cgl"
    assert "MUJOCO_GL" not in os.environ


@pytest.mark.parametrize("device", ["cpu", "nvidia"])
def test_explicit_device_failure_is_not_silently_replaced(monkeypatch, device):
    from hexfellow_deploy.robotics.runtime import core

    def unavailable(config):
        raise worker.CameraWorkerError("requested device unavailable")

    def unintended_fallback(*args, **kwargs):
        pytest.fail("An explicit device request must not silently change devices")

    monkeypatch.setattr(core, "start_camera_render_worker", unavailable)
    monkeypatch.setattr(core, "DasWristCameraRenderer", unintended_fallback)
    runtime = SimpleNamespace(
        manifest=SimpleNamespace(scene_path=Path("unused.xml")),
        scene_factory=SimpleNamespace(camera_calibration_path=Path("unused.json")),
        camera_backend="auto", render_device=device, camera_face_size=None,
        capture_overview=False,
    )
    with pytest.raises(worker.CameraWorkerError, match="requested device unavailable"):
        core.PolicySimCore._create_camera(runtime, None, quality="preview", camera_mode="pinhole")
