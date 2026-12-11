"""The serial-bound head transform is checked on raw stereo evidence before export."""
import copy
from hashlib import sha256
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from hexfellow_demo.head_mount import Candidate, LIFT_FRAME, verify, verify_captures
from hexfellow_demo.nominal_preview import URDF, urdf_camera_pose
from hexfellow_demo.uvc_camera import CalibratedStereo


class HeadMountTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from hexfellow_deploy.robot.upstream import PROJECT_ROOT
        cls.profile = PROJECT_ROOT / "calibration/config/camera/camera_parameters_20261008.json"
        cls.urdf = PROJECT_ROOT / URDF

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.factory = Path(self.directory.name) / "SN32701991.conf"
        lens = "fx=530\nfy=531\ncx=634\ncy=358\nk1=.02\nk2=.008\np1=0\np2=0\nk3=0\n"
        self.factory.write_text("[LEFT_CAM_HD]\n" + lens + "[RIGHT_CAM_HD]\n" + lens +
            "[STEREO]\nRX_HD=.008\nCV_HD=-.01\nRZ_HD=.005\nBaseline=120\nTY=.5\nTZ=.8\n")
        self.c = Candidate.load(self.profile, self.factory, (1280, 720))
        self.height = .37
        self.matrix = self.c.base_from_raw(self.urdf, self.height)
        self.optics = self.c.optics
        self.meta = dict(optics=self.optics, device_name="ZED 2i", device_uid="fixture-port",
                         lift_m=self.height, image_sha256="fixture-image", factory_file=self.factory.name,
                         factory_sha256=self.c.factory_sha256)
        self.raw = np.array([[-.10, -.09, .7], [.10, -.08, .81], [.09, .1, .76], [-.09, .12, .82]])
        base = self.raw @ self.matrix[:3, :3].T + self.matrix[:3, 3]
        right = self.raw @ np.array(self.optics["R_right_from_left"]).T + self.optics["t_right_from_left_m"]
        def project(points, eye):
            pixels, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3),
                                          np.array(self.optics["K_" + eye]), np.array(self.optics["D_" + eye]))
            return pixels[:, 0].tolist()
        self.marks = dict(image_sha256="fixture-image", marks=[
            dict(name=n, role="check", base_xyz_m=b.tolist(), left_uv=l, right_uv=r)
            for n, b, l, r in zip("ABCD", base, project(self.raw, "left"), project(right, "right"))])

    def check(self, *, meta=None, marks=None, error=2., reprojection=1.5, depths=(.65,.85)):
        return verify(self.c, self.meta if meta is None else meta, self.marks if marks is None else marks,
                      depths, error, reprojection, self.urdf)

    def test_actual_urdf_composition_and_full_fixed_lift_export(self):
        lift = urdf_camera_pose(self.urdf, LIFT_FRAME, self.height)
        fitted = np.array(json.loads(self.profile.read_bytes())["cameras"]["head"]["T_parent_from_optical"])
        native_run = CalibratedStereo(dict(self.optics, device_uid="test", device_name="ZED 2i",
            lift_m=self.height, T_base_from_left_raw=np.eye(4).tolist(), usable_depth_range_m=[.65,.85]))
        np.testing.assert_allclose(self.matrix @ native_run.raw_from_rectified, lift @ fitted, atol=1e-12)
        self.assertGreater(np.linalg.norm(self.matrix - lift @ fitted), .001)
        changed = self.c.base_from_raw(self.urdf, self.height + .01)
        np.testing.assert_allclose(changed[:3, 3]-self.matrix[:3, 3], [0.,0.,.01], atol=1e-10)
        np.testing.assert_allclose(changed[:3,:3], self.matrix[:3,:3], atol=1e-10)
        result = self.check()
        np.testing.assert_allclose(result["T_base_from_left_raw"], self.matrix)
        self.assertEqual(result["device_uid"], self.meta["device_uid"])
        self.assertEqual(result["head_mount_validation"]["source_status"], "provisional_landmark_fit")
        for row in result["head_mount_validation"]["references"]:
            self.assertLess(row["error_mm"], .001)

    def test_reversed_theta_feedback_is_usable_by_the_head_camera(self):
        from hexfellow_deploy.robotics.hardware.whole_body import RobotMapping
        from hexfellow_demo.remote_camera import RemoteCamera
        from time import monotonic

        mapping = RobotMapping({"lift_position_mode": "range_max_minus_sdk", "lift_zero_offset_m": 0.0}, "")
        height = mapping.lift_position(.122, [0., .422])
        np.testing.assert_allclose(self.c.base_from_raw(self.urdf, height),
                                   self.c.base_from_raw(self.urdf, .300))
        camera = RemoteCamera().with_lift_reader(lambda: (monotonic(), height))
        self.assertAlmostEqual(camera._height(), .300)

    def test_candidate_is_not_refit_to_a_scene_shift_or_diagnostic_correspondences(self):
        shifted = copy.deepcopy(self.marks)
        for row in shifted["marks"]:
            row["base_xyz_m"][0] += .06
        with self.assertRaisesRegex(ValueError, "60.0 mm"):
            self.check(marks=shifted)
        diagnostic = dict(self.marks, reference_quality="diagnostic_only")
        with self.assertRaisesRegex(ValueError, "Diagnostic-only"):
            self.check(marks=diagnostic)
        with self.assertRaisesRegex(ValueError, "spread-out"):
            self.check(marks=dict(self.marks, marks=self.marks["marks"][:1]))
        with self.assertRaisesRegex(ValueError, "independent check"):
            self.check(marks=dict(self.marks, marks=[dict(r, role="fit") for r in self.marks["marks"]]))
        with self.assertRaisesRegex(ValueError, "Stereo pixel agreement"):
            broken = copy.deepcopy(self.marks)
            broken["marks"][0]["right_uv"][1] += 10
            self.check(marks=broken)

    def test_provenance_native_mode_and_tolerances(self):
        for bad in [dict(factory_sha256="changed"), dict(optics=dict(self.optics, K_left=np.eye(3).tolist())),
                    dict(factory_file="SN9.conf"), dict(image_sha256="other"), dict(device_uid=" "),
                    dict(device_name="other"), dict(lift_m=.75)]:
            with self.subTest(bad=list(bad)), self.assertRaises(ValueError):
                self.check(meta=dict(self.meta, **bad))
        for options in [dict(error=float("nan")), dict(error=-1.), dict(reprojection=float("inf")),
                        dict(error=True), dict(depths=(.5,.5)), dict(depths=(.71,.82))]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.check(**options)
        with self.assertRaisesRegex(ValueError, "serial"):
            Candidate.load(self.profile, self.factory.with_name("SN1234.conf"), (1280, 720))
        with self.assertRaisesRegex(ValueError, "native"):
            Candidate.load(self.profile, self.factory, (1920, 1080))

    def test_single_landmark_across_multiple_poses_requires_same_device_and_fixed_lift(self):
        captures = []
        for i, row in enumerate(self.marks["marks"]):
            meta = dict(self.meta, image_sha256=f"pose-{i}")
            marks = dict(self.marks, image_sha256=meta["image_sha256"], marks=[dict(row, name="screw")])
            captures.append((meta, marks))
        def run(values):
            return verify_captures(self.c, values, [.65,.85], 2., 1.5, self.urdf)
        out = run(captures)
        self.assertEqual(len(out["head_mount_validation"]["captures"]), 4)
        with self.assertRaisesRegex(ValueError, "distinct"):
            run([captures[0]] * 3)
        for bad in [dict(device_uid="other-port"), dict(lift_m=.380)]:
            altered = [*captures[:-1], (dict(captures[-1][0], **bad), captures[-1][1])]
            with self.assertRaisesRegex(ValueError, "same"):
                run(altered)

    def test_verify_cli_writes_a_new_loadable_file_only_after_validation(self):
        from hexfellow_demo import head_mount
        root = Path(self.directory.name)
        folder = root / "capture"
        folder.mkdir()
        ok, png = cv2.imencode(".png", np.zeros((720, 2560, 3), dtype=np.uint8))
        self.assertTrue(ok)
        data = png.tobytes()
        (folder / "pair.png").write_bytes(data)
        digest = sha256(data).hexdigest()
        (folder / "capture.json").write_text(json.dumps(dict(self.meta, image_sha256=digest)))
        (folder / "marks.json").write_text(json.dumps(dict(self.marks, image_sha256=digest)))
        output = root / "fixed.json"
        args = ["verify", str(folder), "--profile", str(self.profile), "--factory", str(self.factory),
                "--max-error-mm", "2", "--verified-depth-range-m", ".65", ".85", "--output", str(output)]
        with patch.object(head_mount, "DEPLOYMENT", self.urdf.parents[2]):
            self.assertEqual(head_mount.main(args), 0)
            original = output.read_bytes()
            profile = json.loads(original)
            self.assertFalse(profile["head_mount_validation"]["source_calibration_accepted"])
            CalibratedStereo(profile)
            with self.assertRaises(SystemExit):
                head_mount.main(args)
            self.assertEqual(output.read_bytes(), original)
            wrong = copy.deepcopy(self.marks)
            wrong["image_sha256"] = digest
            wrong["marks"][0]["base_xyz_m"][1] += .06
            (folder / "marks.json").write_text(json.dumps(wrong))
            invalid_path = root / "invalid.json"
            with self.assertRaises(SystemExit):
                head_mount.main([*args[:-1], str(invalid_path)])
            self.assertFalse(invalid_path.exists())
