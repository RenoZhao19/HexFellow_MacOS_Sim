from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from hexfellow_demo import arm_landmark_capture as capture


class ArmLandmarkCaptureTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.frame = dict(camera_request_s=1.0, camera_received_s=1.02, bracket=[
            dict(earliest_s=.96, latest_s=.99, joints_rad=[0.]*14, lift_m=.42),
            dict(earliest_s=1.03, latest_s=1.06, joints_rad=[.001]*14, lift_m=.42)])
        _, img = cv2.imencode(".png", np.zeros((20,64,3),dtype=np.uint8))
        (self.folder/"pair.png").write_bytes(img.tobytes())
        self.meta = dict(image_sha256=sha256(img.tobytes()).hexdigest(), optics={"eye_size_wh":[32,20]},
                         encoder_frame=self.frame, urdf=capture.URDF,
                         urdf_sha256=capture._sha(capture.ROOT/capture.URDF), lift_m=.42)
        (self.folder/"capture.json").write_text(json.dumps(self.meta))

    def test_bracket_must_cover_exposure_with_stationary_feedback(self):
        q, lift = capture._bracketed_joints(self.frame)
        np.testing.assert_allclose(q, [.0005]*14)
        self.assertEqual(lift,.42)
        self.frame["bracket"][1]["joints_rad"][5] = .03
        with self.assertRaisesRegex(ValueError,"pose changed"):
            capture._bracketed_joints(self.frame)
        self.frame["bracket"][0]["latest_s"] = 1.01
        with self.assertRaisesRegex(ValueError,"bracketing"):
            capture._bracketed_joints(self.frame)

    def test_archive_diagnostic_separate_from_physical_references(self):
        with patch.object(capture,"_pick_eye",return_value=[4.,5.]):
            diagnostic = capture.pick(self.folder, ["9","10"], None)
            diag = json.loads(diagnostic.read_text())
            self.assertEqual(diagnostic.name, "diagnostic_marks.json")
            self.assertEqual(diag["reference_quality"],"diagnostic_only")
            self.assertFalse((self.folder/"marks.json").exists())
            row=diag["marks"][0]
            self.assertEqual(len(row["base_xyz_m"]),3)
            # A measured reference expressed in the same link frame must follow the same FK.
            reference=dict(source="independent synthetic dimensional record",physically_identified=True,
                           landmarks=[row["landmark"]])
            refs=self.folder/"refs.json"
            refs.write_text(json.dumps(reference))
            physical=capture.pick(self.folder, None, refs)
            self.assertEqual(physical.name,"marks.json")
            result=json.loads(physical.read_bytes())
            self.assertEqual(result["reference_quality"],"independent_measured_geometry")
            self.assertEqual(result["marks"][0]["base_xyz_m"], row["base_xyz_m"])
            with self.assertRaises(FileExistsError):
                capture.pick(self.folder, None, refs)

    def test_independent_physical_points_fit_new_calibration_with_one_held_out(self):
        from hexfellow_demo.survey_pose import solve

        k = np.array([[100.,0,64.],[0,100.,40.],[0,0,1.]])
        eyes = [128,80]
        _, img = cv2.imencode(".png", np.zeros((80,256,3),dtype=np.uint8))
        (self.folder/"pair.png").write_bytes(img.tobytes())
        self.meta.update(image_sha256=sha256(img.tobytes()).hexdigest(),
                         factory_file="SN-synthetic.conf",factory_sha256="synthetic",
                         device_name="ZED 2i",device_uid="test",
                         optics=dict(eye_size_wh=eyes, K_left=k.tolist(), K_right=k.tolist(),
                                     D_left=[0.]*5, D_right=[0.]*5,R_right_from_left=np.eye(3).tolist(),
                                     t_right_from_left_m=[-.12,0.,0.]))
        (self.folder/"capture.json").write_text(json.dumps(self.meta))
        xyz=np.array([[-.10,-.09,.8],[.13,-.04,.79],[0.,.08,.85],[.03,.01,.87]])
        targets=xyz+[.14,-.06,.25]
        refs=self.folder/"refs.json"
        refs.write_text(json.dumps(dict(source="synthetic geometry",physically_identified=True,landmarks=[
            dict(name=n, frame="maver_x4_asm_maver_x4_base_link",xyz_m=p.tolist())
            for n,p in zip("ABCD", targets)])))
        pixels=[]
        for pt in xyz:
            for translation in (np.zeros(3),np.array([-.12,0.,0.])):
                projected=k@(pt+translation)
                pixels.append((projected[:2]/projected[2]).tolist())
        with self.assertRaisesRegex(ValueError,"separate reference"):
            capture.pick(self.folder,None,refs,fit_names=["A","B","C","D"])
        with patch.object(capture,"_pick_eye",side_effect=pixels):
            document=json.loads(capture.pick(self.folder,None,refs,fit_names=["A","B","C"]).read_bytes())
        self.assertEqual([m["role"] for m in document["marks"]],["fit","fit","fit","check"])
        result=solve(self.meta,document,[.65,1.1],5.,1.5)
        np.testing.assert_allclose(np.asarray(result["T_base_from_left_raw"])[:3,3],[.14,-.06,.25], atol=1e-7)
        self.assertEqual(result["survey"]["marks"][-1]["role"],"check")
