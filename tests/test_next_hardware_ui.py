"""Read-only UI contract; opens a loopback HTTP server, never a robot."""
import importlib.util
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest


spec = importlib.util.spec_from_file_location("next_hardware_ui", Path(__file__).parents[1]/"scripts/next_hardware_ui.py")
ui = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ui)


def test_snapshot_copies_and_publication_age():
    clock = [10.]
    shared = ui.Shared(clock=lambda: clock[0])
    assert shared.snapshot()["update_age_s"] is None
    source = {"state": "ready", "left": {"motor": np.arange(7.)}}
    shared.publish(source)
    source["left"]["motor"][0] = 999
    result = shared.snapshot()
    assert result["left"]["motor"][0] == 0
    result["left"]["motor"][1] = 999
    clock[0] += .8
    assert shared.snapshot()["left"]["motor"][1] == 1
    assert shared.snapshot()["update_age_s"] == pytest.approx(.8)
    assert shared.snapshot()["revision"] == 1


def test_missing_and_nonfinite_remain_unavailable():
    shared = ui.Shared()
    shared.publish({"left": {"raw_norm_nm": np.nan, "motor": np.array([np.inf, -np.inf, 0.])},
                    "count": np.int64(2), "right": None})
    result = shared.snapshot()
    assert result["left"]["raw_norm_nm"] is None
    assert result["left"]["motor"] == [None, None, 0.]
    assert result["right"] is None
    assert result["count"] == 2
    json.dumps(result, allow_nan=False)


def test_bad_publication_preserves_last_snapshot():
    shared = ui.Shared()
    shared.publish({"state": "holding"})
    with pytest.raises(TypeError):
        shared.publish({"bad": object()})
    with pytest.raises(TypeError):
        shared.publish([])
    assert shared.snapshot()["state"] == "holding"
    assert shared.snapshot()["revision"] == 1


def test_readonly_http_routes():
    shared = ui.Shared()
    shared.publish({"phase": "ready", "left": {"raw_norm_nm": .3}, "right": {"raw_norm_nm": .0}})
    server = ui.start_server(shared, 0)
    try:
        assert server.server_address[0] == "127.0.0.1"
        url = f"http://127.0.0.1:{server.server_port}"
        with urlopen(url) as response:
            html = response.read().decode()
            assert response.headers["Cache-Control"] == "no-store"
            assert "Measured motor" in html and "Predicted free" in html
            assert "L2 norm" in html and "update_age_s" in html
            assert "data.phase??data.state??'warming'" in html
            assert "https://" not in html
        with urlopen(url+"/state") as response:
            state = json.load(response)
            assert state["phase"] == "ready"
            assert state["left"]["raw_norm_nm"] == .3
            assert state["right"]["raw_norm_nm"] == 0.
        with pytest.raises(HTTPError) as unknown:
            urlopen(url+"/command")
        assert unknown.value.code == 404
        for method in ("POST", "PUT", "PATCH", "DELETE"):
            with pytest.raises(HTTPError) as blocked:
                urlopen(Request(url+"/command", data=b'{"action":"resume"}', method=method))
            assert blocked.value.code == 405
        assert shared.snapshot()["revision"] == 1
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("port", [-1, 65536, True, 1.5, "8766"])
def test_invalid_port(port):
    with pytest.raises(ValueError):
        ui.start_server(ui.Shared(), port)


@pytest.mark.parametrize("phase", ["warming", "ready", "holding", "following", "fault", "finished"])
def test_runtime_phase_packets_preserved(phase):
    shared = ui.Shared()
    assert shared.snapshot()["phase"] == "warming"
    shared.publish({"phase": phase, "state": "following", "left": {"raw_norm_nm": .3}})
    result = shared.snapshot()
    assert result["phase"] == phase
    assert result["state"] == "following"
    # Browser prefers runtime phase; legacy state is only a fallback.
    assert "const state=data.phase??data.state??'warming'" in ui.PAGE
    assert "fault=state==='fault'" in ui.PAGE
    assert "stopped=['stopped','finished','cancelled'].includes(state)" in ui.PAGE
