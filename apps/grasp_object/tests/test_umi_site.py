"""The panel, native execution and NEXT force probe must use the same pinch point."""
from dataclasses import asdict
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hexfellow_demo.controller import Config
from hexfellow_demo.physical_site import load_plan_site, load_site
from hexfellow_demo.umi_tool import resolve_arm_tool


@unittest.skipUnless(find_spec("hexfellow_deploy"), "requires the local hardware runtime")
class ToolSiteTests(unittest.TestCase):
    def test_explicit_model_and_existing_measured_site_load_consistently(self):
        import hexfellow_deploy
        import qpsolvers  # Load shared libraries before the hardware runtime.
        from unittest.mock import patch

        root = Path(hexfellow_deploy.__file__).resolve().parents[2]
        panel = {"endpoints": {side: {"address": "127.0.0.1", "port": port}
                               for side, port in [("left", 9321), ("right", 9322), ("lift", 9323)]}}
        arm = dict(side="right", tool_model="umi_v1.1", tool_opening_deg=20.,
                   workspace_min_m=[-1, -1, -1], workspace_max_m=[1, 1, 2],
                   admittance_m_per_ns=.002, max_yield_speed_m_s=.01, max_yield_travel_m=.03)
        document = dict(arm=arm, pick=asdict(Config()), camera={"port": 8769},
                        umi={"state_dir": ".", "open_deg": 30, "grasp_deg": 10},
                        force_limits={"min_singular_m": .001, "max_unexplained_torque_nm": 2.,
                                      "max_force_n": 100.})
        with TemporaryDirectory() as tmp, patch("hexfellow_demo.physical_site.panel_files",
                return_value=(root, panel, root / "mapping", root / "checkpoint")):
            site = Path(tmp) / "site.json"
            for measured in (None, [.005, .006, .007]):
                arm["tcp_offset_m"] = measured
                site.write_text(json.dumps(document))
                offset, label = resolve_arm_tool(arm)
                self.assertIsNotNone(offset)
                self.assertEqual(load_plan_site(site).settings.tcp_offset_m, offset)
                self.assertEqual(load_site(site).settings.tcp_offset_m, offset)
                self.assertEqual(load_plan_site(site).selected_tool, label)
                self.assertEqual(load_site(site).selected_tool, label)
            del arm["tool_model"], arm["tool_opening_deg"], arm["tcp_offset_m"]
            site.write_text(json.dumps(document))
            for load in (load_plan_site, load_site):
                with self.assertRaisesRegex(ValueError, "arm.tcp_offset_m"):
                    load(site)
