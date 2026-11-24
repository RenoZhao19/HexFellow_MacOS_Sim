"""Mac CLI must use MuJoCo's UI dispatcher, without requiring X11."""
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace

import pytest

from hexfellow_deploy import viewer_launcher
from hexfellow_deploy.cli import supervise_run


def test_supervisor_target_can_be_resolved_in_a_spawned_interpreter():
    assert pickle.loads(pickle.dumps(supervise_run)) is supervise_run


def test_linux_missing_display_fails_before_importing_renderer(monkeypatch):
    monkeypatch.setattr(sys, 'platform', 'linux')
    monkeypatch.delenv('DISPLAY', raising=False)
    with pytest.raises(RuntimeError, match='desktop DISPLAY'):
        viewer_launcher.prepare_viewer()


def test_mac_reexec_preserves_arguments_and_uses_environment_launcher(monkeypatch, tmp_path):
    import mujoco.viewer
    from hexfellow_deploy import platform_support
    launcher = tmp_path / 'bin' / 'mjpython'
    launcher.parent.mkdir()
    launcher.touch()
    monkeypatch.setattr(sys, 'platform', 'darwin')
    monkeypatch.setattr(sys, 'prefix', str(tmp_path))
    monkeypatch.setattr(sys, 'argv', ['hexfellow-deploy', '--interactive-ik', '--output', 'runs/my run'])
    monkeypatch.delenv('DISPLAY', raising=False)
    monkeypatch.setattr(platform_support, 'configure_mujoco_gl', lambda: 'cgl')
    monkeypatch.setattr(mujoco.viewer, '_MJPYTHON', None)
    called = []
    monkeypatch.setattr(viewer_launcher.os, 'execv', lambda *args: called.append(args))
    viewer_launcher.prepare_viewer()
    assert called == [(str(launcher), [str(launcher), '-m', 'hexfellow_deploy.cli',
                                     '--interactive-ik', '--output', 'runs/my run'])]


def test_mac_already_under_mjpython_does_not_reexec(monkeypatch):
    import mujoco.viewer
    from hexfellow_deploy import platform_support
    monkeypatch.setattr(sys, 'platform', 'darwin')
    monkeypatch.delenv('DISPLAY', raising=False)
    monkeypatch.setattr(platform_support, 'configure_mujoco_gl', lambda: 'cgl')
    monkeypatch.setattr(mujoco.viewer, '_MJPYTHON', SimpleNamespace())
    monkeypatch.setattr(viewer_launcher.os, 'execv', lambda *args: pytest.fail('Unexpected re-exec'))
    viewer_launcher.prepare_viewer()


def test_mac_missing_launcher_has_setup_instruction(monkeypatch, tmp_path):
    import mujoco.viewer
    from hexfellow_deploy import platform_support
    monkeypatch.setattr(sys, 'platform', 'darwin')
    monkeypatch.setattr(sys, 'prefix', str(tmp_path))
    monkeypatch.setattr(platform_support, 'configure_mujoco_gl', lambda: 'cgl')
    monkeypatch.setattr(mujoco.viewer, '_MJPYTHON', None)
    with pytest.raises(RuntimeError, match='setup_sim.sh'):
        viewer_launcher.prepare_viewer()
