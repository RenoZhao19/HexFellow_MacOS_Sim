"""Setup must not replace another laptop's calibration or promote its checks."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


SPEC = importlib.util.spec_from_file_location(
    "panel_setup", Path(__file__).resolve().parents[1] / "scripts" / "panel_setup.py"
)
panel_setup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(panel_setup)


def make_bundle(root):
    bundle = root / "deployments" / "robot"
    config = bundle / "configs" / "local"
    config.mkdir(parents=True)
    (config / "panel.json").write_text('{"interface": "en14"}\n')
    mapping = {"review": {"hardware_limits_verified": False}, "offsets": [0.2]}
    (config / "mapping.json").write_text(json.dumps(mapping))
    run = bundle / "runs" / "model"
    run.mkdir(parents=True)
    (run / "best.pt").write_bytes(b"checkpoint\x00\xff")
    return bundle


def test_install_copies_exact_bytes_and_preserves_local_calibration(tmp_path):
    bundle = make_bundle(tmp_path)
    local = tmp_path / "configs" / "local"
    local.mkdir(parents=True)
    existing = '{"interface": "en9", "custom": true}\n'
    (local / "panel.json").write_text(existing)
    assert panel_setup.install_deployment(tmp_path, "robot") == (2, 1)
    assert (local / "panel.json").read_text() == existing
    assert (local / "mapping.json").read_bytes() == (bundle / "configs/local/mapping.json").read_bytes()
    assert (tmp_path / "runs/model/best.pt").read_bytes() == b"checkpoint\x00\xff"
    # Subsequent setup also preserves a checkpoint replaced by the user.
    (tmp_path / "runs/model/best.pt").write_bytes(b"new user's model")
    assert panel_setup.install_deployment(tmp_path, "robot") == (0, 3)
    assert (tmp_path / "runs/model/best.pt").read_bytes() == b"new user's model"


@pytest.mark.parametrize("name", ["../robot", "/tmp/robot", "robot/../robot", ""])
def test_invalid_deployment_name_rejected(tmp_path, name):
    make_bundle(tmp_path)
    with pytest.raises(ValueError, match="Invalid deployment"):
        panel_setup.install_deployment(tmp_path, name)
    assert not (tmp_path / "configs").exists()


def test_destination_symlink_is_rejected_before_any_copy(tmp_path):
    make_bundle(tmp_path)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (tmp_path / "runs").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        panel_setup.install_deployment(tmp_path, "robot")
    assert not (tmp_path / "configs").exists()
    assert not list(outside.iterdir())


def test_source_symlink_is_rejected(tmp_path):
    bundle = make_bundle(tmp_path)
    (bundle / "runs/model/link").symlink_to(bundle / "configs/local/panel.json")
    with pytest.raises(ValueError, match="symlink"):
        panel_setup.install_deployment(tmp_path, "robot")
    assert not (tmp_path / "configs").exists()


def test_file_in_destination_parent_is_reported_before_copy(tmp_path):
    make_bundle(tmp_path)
    (tmp_path / "runs").write_text("not a directory")
    with pytest.raises(ValueError, match="parent is not a directory"):
        panel_setup.install_deployment(tmp_path, "robot")
    assert not (tmp_path / "configs").exists()


def test_connection_only_setup_needs_no_model_or_gallery(tmp_path):
    messages = []
    assert panel_setup.check_panel_assets(tmp_path, messages.append) == 0
    assert any("Connection page can still open" in message for message in messages)
    local = tmp_path / "configs/local"
    local.mkdir(parents=True)
    (local / "panel.json").write_text('{"output": "runs/old_gallery"}')
    messages.clear()
    assert panel_setup.check_panel_assets(tmp_path, messages.append) == 0
    assert any("Optional trajectory gallery is absent" in message for message in messages)


def test_configured_missing_assets_fail_with_paths_without_importing_models(tmp_path):
    local = tmp_path / "configs/local"
    local.mkdir(parents=True)
    (local / "panel.json").write_text('{"checkpoint": "runs/missing.pt", "mapping": []}')
    messages = []
    assert panel_setup.check_panel_assets(tmp_path, messages.append) == 2
    assert any(str(tmp_path / "runs/missing.pt") in message for message in messages)
    assert any("mapping must be a nonempty path string" in message for message in messages)


def test_malformed_config_fails_cleanly(tmp_path):
    local = tmp_path / "configs/local"
    local.mkdir(parents=True)
    (local / "panel.json").write_text("not json")
    messages = []
    assert panel_setup.check_panel_assets(tmp_path, messages.append) == 1
    assert messages[0].startswith("FAIL ")


def test_existing_wrong_python_is_rejected_before_native_imports(tmp_path, monkeypatch):
    monkeypatch.setattr(panel_setup.sys, "version_info", (3, 12, 0))
    calls = []
    monkeypatch.setattr(panel_setup.importlib, "import_module", calls.append)
    with pytest.raises(RuntimeError, match="Expected Python 3.10"):
        panel_setup.native_check(tmp_path)
    assert calls == []


def test_editable_install_in_another_checkout_is_not_reused(tmp_path, monkeypatch):
    monkeypatch.setattr(panel_setup.sys, "version_info", (3, 10, 0))
    monkeypatch.setattr(panel_setup.sys, "platform", "linux")
    calls = []

    def imported(name):
        calls.append(name)
        return SimpleNamespace(__file__=str(tmp_path / "other_checkout" / "__init__.py"))

    monkeypatch.setattr(panel_setup.importlib, "import_module", imported)
    with pytest.raises(RuntimeError, match="another checkout"):
        panel_setup.native_check(tmp_path)
    assert calls == ["hexfellow_deploy"]
