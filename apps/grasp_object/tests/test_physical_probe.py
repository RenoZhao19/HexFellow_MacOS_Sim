"""Exercise physical-probe CLI wiring and force logging with a shadow transport."""
from contextlib import nullcontext, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec("hexfellow_deploy"), "requires the physical deployment environment")
class PhysicalProbeTests(unittest.TestCase):
    def test_probe_uses_only_shadow_transport_and_logs_distinct_unqualified_readings(self):
        if not find_spec("hexfellow_deploy.next"):
            self.skipTest("requires the NEXT deployment environment")
        import qpsolvers
        import hexfellow_deploy
        from hexfellow_demo.physical_probe import probe

        root = Path(hexfellow_deploy.__file__).resolve().parents[2]
        panel = dict(endpoints={s: {"address": "127.0.0.1", "port": p}
                                for s, p in [("left", 9321), ("right", 9322)]})
        mapping = SimpleNamespace(effective_review={"mapping_checked": True}, sha256="fixture")
        state = dict(ready=True, mode="monitor", q=[1.1, .4, .4, 1.3, -1.9, .6, .2] * 2,
                     bias_nm=[0.] * 14, right=dict(residual=[0.] * 7))
        source = SimpleNamespace(snapshot=lambda: state)

        def shadow(config, supplied_source):
            self.assertIs(config.execute, False)
            self.assertIs(config.pilot, False)
            self.assertIs(config.observe_motion, True)
            self.assertEqual(config.arms, ("left", "right"))
            self.assertIs(supplied_source, source)
            stamp = monotonic() - .005
            state.update(feedback_times={"right": stamp}, time_s=stamp)
            for elapsed in (0., .01):
                config.report(dict(elapsed_s=elapsed, reason="aligned"))
            return {"completed": True}

        with TemporaryDirectory() as temporary:
            site = Path(temporary) / "probe.json"
            output = Path(temporary) / "run"
            site.write_text(json.dumps({"arm": {"side": "right", "tcp_offset_m": [0.,0.,.03]}}))
            with patch("hexfellow_demo.physical_probe.panel_files", return_value=(root, panel, "m.json", "c.pt")), \
                 patch("hexfellow_deploy.robotics.hardware.whole_body.RobotMapping.load", return_value=mapping), \
                 patch("hexfellow_demo.next_force.next_monitor", return_value=nullcontext(source)), \
                 patch("hexfellow_deploy.robotics.hardware.position_stream.run_stream_hardware", shadow), \
                 redirect_stdout(StringIO()):
                probe(site, output, 1.)
            rows = (output / "pinch_force.jsonl").read_text().splitlines()
            self.assertEqual(len(rows), 1)
            row = json.loads(rows[0])
            self.assertEqual(row["quality"], "uncommissioned")
            self.assertEqual(row["force_base_n"], [0.,0.,0.])
            self.assertEqual(row["sample_s"], state["time_s"])
