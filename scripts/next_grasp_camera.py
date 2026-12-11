#!/usr/bin/env python3
"""The head camera for the control panel's Grasp page: a live picture and the grasp point.

Run by the vision environment (configs/local/vision-venv), started by scripts/next_panel.py:

  next_grasp_camera.py --factory SN.conf --pose '[[...], ...]' --weights yolo11n.pt --frame live.jpg

``--pose`` is the camera in the robot base (target_camera.base_from_optical) as JSON.
Seven times a second the rectified left image, with the last boxes and grasp point drawn
in, is written to ``--frame``. In between, as fast as it goes (about once a second), the
detector looks for ``--label`` and the stereo depth places it: one line of JSON on stdout
each time, {"event": "camera", "target": [x, y, z] or null, ...}. Lines on stdin: ``alive``
(silence for 5 s, or a closed pipe, ends it), ``pause`` (picture only, while the arm
moves: the control loop needs the processor) and ``detect``.

``--images`` replays saved ``*_raw.png`` frames in place of the camera.
"""
import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from hexfellow_deploy.next import target_camera as camera
from next_grasp_yolo import boxes

PREVIEW_S = .15
QUIET_S = 5.


class Feed:
    """The newest packed frame, from the ZED or from saved frames, one a second."""

    def __init__(self, images):
        self.images = [cv2.imread(str(path)) for path in images]
        self.device = None if self.images else camera.open_camera()
        self.frame, self.count = None, 0
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while True:
            if self.device is None:
                self.frame = self.images[int(time.monotonic()) % len(self.images)]
                time.sleep(.1)
            else:
                ok, frame = self.device.read()
                self.frame = frame if ok else self.frame
            self.count += 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--factory", type=Path, required=True)
    parser.add_argument("--pose", type=json.loads, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--frame", type=Path, required=True)
    parser.add_argument("--label", default="bottle")
    parser.add_argument("--offset", type=json.loads, default=(0., 0., 0.), help="JSON, base metres")
    parser.add_argument("--images", type=Path, nargs="*", default=())
    args = parser.parse_args(argv)
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)  # the robot's control loop runs beside this
    cv2.setNumThreads(2)
    stereo, pose, model = camera.Stereo(args.factory), np.array(args.pose, dtype=float).reshape(4, 4), YOLO(str(args.weights))
    said = dict(alive=time.monotonic(), pause=False, gone=False)

    def listen():
        for line in sys.stdin:
            said["alive"] = time.monotonic()
            if line.strip() in ("pause", "detect"):
                said["pause"] = line.strip() == "pause"
        said["gone"] = True
    threading.Thread(target=listen, daemon=True).start()

    def tell(**event):
        print(json.dumps(dict(event="camera", at=time.time(), label=args.label, **event)), flush=True)
    try:
        feed = Feed(args.images)
    except RuntimeError as error:
        tell(problem=str(error), target=None, boxes=[], seen=[], detecting=False)
        return 1
    seen = dict(boxes=[], point=None, text="")

    def preview():
        width = stereo.size[0]
        while True:
            time.sleep(PREVIEW_S)
            if feed.frame is None:
                continue
            left = cv2.remap(feed.frame[:, :width], *stereo.maps[0], cv2.INTER_LINEAR)
            picture = camera.annotate(left, seen["point"], stereo, pose, seen["boxes"], seen["text"])
            path = args.frame.with_suffix(".part")
            path.write_bytes(cv2.imencode(".jpg", cv2.resize(picture, (960, 540)), [cv2.IMWRITE_JPEG_QUALITY, 80])[1])
            os.replace(path, args.frame)
    threading.Thread(target=preview, daemon=True).start()

    looked = -1
    while not said["gone"] and time.monotonic() - said["alive"] < QUIET_S:
        if said["pause"] or feed.frame is None or feed.count == looked:
            if said["pause"] and seen["boxes"]:
                seen.update(boxes=[], point=None, text="")
                tell(problem=None, target=None, boxes=[], seen=[], detecting=False)
            time.sleep(.05)
            continue
        looked, started = feed.count, time.monotonic()
        image, cloud = camera.base_points(feed.frame, stereo, pose)
        found, labels = boxes(model, image, args.label)
        thing, problem = None, f"No {args.label} in view" + (f"; the detector sees {', '.join(labels)}" if labels else "")
        for box in found:  # the best box first
            try:
                thing = camera.locate(cloud, pose[:3, 3], box[1:])
                break
            except ValueError as error:
                problem = str(error)
        if thing is None:
            seen.update(boxes=found, point=None, text="")
            tell(problem=problem, target=None, boxes=found, seen=labels, detecting=True)
            continue
        target = thing["target"] + np.array(args.offset)
        seen.update(boxes=found, point=thing["target"], text="x %.3f  y %.3f  z %.3f m" % tuple(target))
        tell(problem=None, target=target.tolist(), boxes=found, seen=labels, detecting=True,
             seconds=time.monotonic() - started, confidence=found[0][0],
             object=dict(height_m=thing["top"] - thing["table"], width_m=2 * thing["radius"],
                         table_m=thing["table"], edge_m=thing["edge"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
