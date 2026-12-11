import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None

from hexfellow_demo.survey_pose import _save_new, read_capture, solve


@unittest.skipIf(cv2 is None, "Survey tests use the vision environment")
class SurveyPoseTests(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[550.,0,637],[0,548.,355],[0,0,1.]])
        self.d = np.array([.03,-.02,.002,.001,.005])
        self.stereo_rot = np.array([.005,.003,-.002])
        self.stereo_t = np.array([-.12,-.0002,.0005])
        self.camera = np.array([[-.12,-.06,.9], [.14,-.04,.9], [.05,.13,.9], [.02,.08,.81]])
        self.base_rot = cv2.Rodrigues(np.array([.3,-.15,.17]))[0]
        self.base_t = np.array([.13,.05,.8])
        self.meta = dict(image_sha256="pair hash", factory_file="SN123.conf", factory_sha256="factory hash",
                         device_name="ZED 2i", device_uid="unit", lift_m=.2,
                         optics=dict(eye_size_wh=[1280,720], K_left=self.k.tolist(), K_right=self.k.tolist(),
                                     D_left=self.d.tolist(), D_right=self.d.tolist(),
                                     R_right_from_left=cv2.Rodrigues(self.stereo_rot)[0].tolist(),
                                     t_right_from_left_m=self.stereo_t.tolist()))

    def marks(self):
        base = self.camera @ self.base_rot.T + self.base_t
        left = cv2.projectPoints(self.camera, np.zeros(3), np.zeros(3), self.k, self.d)[0][:,0,:]
        right = cv2.projectPoints(self.camera, self.stereo_rot, self.stereo_t, self.k, self.d)[0][:,0,:]
        return dict(image_sha256=self.meta["image_sha256"],
                    marks=[dict(name=name, role="check" if name=="D" else "fit",
                                base_xyz_m=b.tolist(),left_uv=l.tolist(),right_uv=r.tolist())
                           for name,b,l,r in zip("ABCD", base,left,right)])

    def test_recovers_raw_optical_pose_with_planar_training_and_elevated_holdout(self):
        calib = solve(self.meta,self.marks(),[.5,1.1],8,1.5)
        t=np.array(calib["T_base_from_left_raw"])
        np.testing.assert_allclose(t[:3,:3], self.base_rot, atol=1e-6)
        np.testing.assert_allclose(t[:3,3], self.base_t, atol=1e-6)
        self.assertEqual(calib["survey"]["marks"][-1]["error_mm"],0.)

    def test_holdout_is_independent(self):
        marks=self.marks()
        marks["marks"][-1]["base_xyz_m"][1] += .025
        with self.assertRaisesRegex(ValueError,r"D \(check\) 25"):
            solve(self.meta,marks,[.5,1.1],8,1.5)

    def test_bad_stereo_match_or_collinear_fit_rejected(self):
        marks=self.marks()
        marks["marks"][0]["right_uv"][1]+=8
        with self.assertRaisesRegex(ValueError,"pixel agreement"):
            solve(self.meta,marks,[.5,1.1],8,1.5)
        self.camera[2]=(self.camera[0]+self.camera[1])/2
        with self.assertRaisesRegex(ValueError,"Spread"):
            solve(self.meta,self.marks(),[.5,1.1],8,1.5)

    def test_pair_integrity_and_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            data=cv2.imencode(".png",np.zeros((720,2560,3),np.uint8))[1].tobytes()
            self.meta["image_sha256"]=hashlib.sha256(data).hexdigest()
            (folder/"capture.json").write_text(json.dumps(self.meta))
            _save_new(folder/"pair.png",data)
            with self.assertRaises(FileExistsError):
                _save_new(folder/"pair.png",b"new data")
            self.assertEqual(read_capture(folder)[1].shape,(720,2560,3))
            (folder/"pair.png").write_bytes(b"wrong image")
            with self.assertRaisesRegex(ValueError,"no longer matches"):
                read_capture(folder)
