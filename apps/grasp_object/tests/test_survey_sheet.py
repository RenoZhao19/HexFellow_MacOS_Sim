import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from hexfellow_demo.survey_pose import solve
from hexfellow_demo.survey_sheet import read_sheet


class PrintedSheetTests(unittest.TestCase):
    def test_perspective_stereo_calibration_and_held_out_measurement(self):
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        base_a = np.array([.552, -.055, .5125])
        # A pitched, rectilinear camera views the level sheet; distortion is applied in both eyes.
        rotation, _ = cv2.Rodrigues(np.array([.28, -.13, .19]))
        center_a = np.array([.055, -.085, .83])
        k = np.array([[880., 0, 635], [0, 883., 356.], [0, 0, 1.]])
        distortion = np.array([-.09, .045, .0008, -.001, 0])
        baseline = np.array([-.12, 0, 0])
        sheet = np.array([[0., 0, 0], [.16, 0, 0], [0, .14, 0], [.16, .14, 0]])
        corners = .016 * np.array([[-1,-1,0], [1,-1,0], [1,1,0], [-1,1,0]])
        src = np.float32([[0,0], [179,0], [179,179], [0,179]])
        pair = []
        exact = []
        for eye_offset in (np.zeros(3), baseline):
            view = np.full((720, 1280), 255, dtype=np.uint8)
            def project(local):
                cam = np.atleast_2d(local) @ rotation.T + center_a + eye_offset
                return cv2.projectPoints(cam, np.zeros(3), np.zeros(3), k, distortion)[0].reshape(-1, 2)
            for i, center in enumerate(sheet):
                marker = cv2.aruco.generateImageMarker(dictionary, i, 180)
                to = project(center + corners).astype(np.float32)
                transform = cv2.getPerspectiveTransform(src, to)
                view = np.minimum(view, cv2.warpPerspective(marker, transform, (1280, 720), borderValue=255))
            pair.append(view)
            exact.append(project(sheet))
        optics = dict(eye_size_wh=[1280,720], K_left=k.tolist(), K_right=k.tolist(),
                      D_left=distortion.tolist(), D_right=distortion.tolist(),
                      R_right_from_left=np.eye(3).tolist(), t_right_from_left_m=baseline.tolist())
        image = np.hstack(pair)
        meta = dict(optics=optics, factory_file="SNfixture.conf", factory_sha256="fixture",
                    device_name="ZED 2i", device_uid="fixture", lift_m=.422)
        with TemporaryDirectory() as path:
            folder = Path(path)
            def save_pair(frame):
                raw = cv2.imencode(".png", frame)[1].tobytes()
                meta["image_sha256"] = hashlib.sha256(raw).hexdigest()
                (folder/"pair.png").write_bytes(raw)
                (folder/"capture.json").write_text(json.dumps(meta))
            save_pair(image)
            a_cm, d_cm = [34.,19.5,35.], [50.,5.5,35.]
            marks_file = read_sheet(folder, a_cm, d_cm)
            document = json.loads(marks_file.read_bytes())
            for eye, truth in zip(("left","right"), exact):
                measured = np.array([m[f"{eye}_uv"] for m in document["marks"]])
                np.testing.assert_allclose(measured, truth, atol=.7)
            np.testing.assert_allclose([m["base_xyz_m"] for m in document["marks"]], sheet + base_a)
            cal = solve(meta, document, [.65,1.05], 5., 1.5)
            self.assertLess(cal["survey"]["marks"][-1]["error_mm"], 5.)
            with self.assertRaises(FileExistsError):
                read_sheet(folder, a_cm, d_cm)
            marks_file.unlink()
            read_sheet(folder, a_cm, [50.,5.5,38.])
            with self.assertRaisesRegex(ValueError, r"D \(check\)"):
                solve(meta, json.loads(marks_file.read_bytes()), [.65,1.05], 5., 1.5)
            marks_file.unlink()
            # Hide all tags in just the right eye. No partial result is saved.
            image[:,1280:] = 255
            save_pair(image)
            with self.assertRaisesRegex(ValueError, "Right eye sees 0"):
                read_sheet(folder, a_cm, d_cm)
            self.assertFalse(marks_file.exists())
