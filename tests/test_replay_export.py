"""CLI boundaries for optional post-replay export; never connect to a device."""
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def replay(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location('replay_export_test', ROOT/'scripts/replay_next_position.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'prepare', lambda *args: (
        np.array([0., .01]), np.zeros((2, 14)), {'pilot': bool(args[1])}))
    hardware = ModuleType('hexfellow_deploy.robotics.hardware.next_position')
    hardware.run_hardware = lambda *args: {'completed': True}
    exporter = ModuleType('hexfellow_deploy.next.export')
    calls = []
    exporter.export_recordings = lambda sources, output, **kwargs: calls.append((sources, output, kwargs)) or {
        'episodes': [{'path': 'episode_0000.npz'}], 'invalid_rows': 3,
        'export_complete': True, 'training_admitted': False}
    monkeypatch.setitem(sys.modules, hardware.__name__, hardware)
    monkeypatch.setitem(sys.modules, exporter.__name__, exporter)
    argv = ['replay_next_position.py', '--spec', str(tmp_path/'spec.json'),
            '--output', str(tmp_path/'run'), '--export-split', 'train']
    return module, hardware, exporter, calls, argv


def live_args():
    return ['--left-url', 'mock:left', '--right-url', 'mock:right', '--mapping', 'mock.json',
            '--confirm-zero-checked', '--confirm-workspace-clear', '--confirm-estop-ready']


@pytest.mark.parametrize('mode', [None, '--probe'])
def test_plan_and_probe_do_not_export(replay, monkeypatch, mode):
    module, _, _, calls, argv = replay
    monkeypatch.setattr(sys, 'argv', argv + ([mode] + live_args() if mode else []))
    assert module.main() == 0
    assert calls == []


def test_pilot_cannot_be_requested_for_training_export(replay, monkeypatch):
    module, _, _, calls, argv = replay
    monkeypatch.setattr(sys, 'argv', argv + ['--pilot'])
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2
    assert calls == []


def test_failed_motion_does_not_export(replay, monkeypatch):
    module, hardware, _, calls, argv = replay
    hardware.run_hardware = lambda *args: {'completed': False, 'failure': 'stale feedback'}
    monkeypatch.setattr(sys, 'argv', argv + ['--execute'] + live_args())
    assert module.main() == 1
    assert calls == []


def test_successful_motion_exports_without_admitting_unreviewed_hardware(replay, monkeypatch, tmp_path):
    module, _, _, calls, argv = replay
    monkeypatch.setattr(sys, 'argv', argv + ['--execute'] + live_args())
    assert module.main() == 0
    assert calls == [([tmp_path/'run/next_raw'], tmp_path/'run/aligned', {'split': 'train'})]
    result = json.loads((tmp_path/'run/result.json').read_text())
    assert result['completed'] and result['export']['completed']
    assert result['export']['episodes'] == 1
    assert not result['export']['training_admitted']
    assert result['export']['review_required']


@pytest.mark.parametrize('empty', [False, True])
def test_export_failure_preserves_motion_success_and_reports_distinct_exit(replay, monkeypatch, tmp_path, empty):
    module, _, exporter, _, argv = replay
    def fail(*args, **kwargs):
        if empty:
            return {'episodes': [], 'invalid_rows': 60, 'export_complete': False, 'training_admitted': False}
        raise ValueError('incomplete raw log')
    exporter.export_recordings = fail
    monkeypatch.setattr(sys, 'argv', argv + ['--execute'] + live_args())
    assert module.main() == 2
    result = json.loads((tmp_path/'run/result.json').read_text())
    assert result['completed']
    assert not result['export']['completed']
    assert not result['export']['training_admitted']
