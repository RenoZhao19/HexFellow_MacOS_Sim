#!/usr/bin/env python3
"""The boxes of one object class in an image, as one line of JSON, best first.

Run by the vision environment (configs/local/vision-venv, which holds ultralytics),
not by the robot's: ``next_grasp.py`` calls it on the rectified left image, and
``next_grasp_camera.py`` uses ``boxes`` on every frame it looks at.

  next_grasp_yolo.py WEIGHTS IMAGE LABEL  ->  {"boxes": [[confidence, u0, v0, u1, v1], ...], "seen": [labels]}

A bottle 0.4 m ahead on the table is 70 pixels wide of 1280, seen from above; the small
model is unsure of it and its confidence changes with what else is in the picture. So
it looks three times at full resolution: at the whole image, and at two windows, half
the width each, on the lower half, where the table in front of the robot is.
"""
import json
import sys


def boxes(model, picture, label):
    """([confidence, u0, v0, u1, v1] of every ``label`` in the BGR ``picture``, best first; all labels seen)."""
    height, width = picture.shape[:2]
    found = []
    for left, top, right in ((0, 0, width), (3 * width // 8, height // 2, 7 * width // 8), (width // 2, height // 2, width)):
        result = model(picture[top:, left:right], conf=.2, imgsz=32 * ((right - left + 31) // 32), verbose=False)[0]
        found += [(float(box.conf), result.names[int(box.cls)],
                   [float(edge) + shift for edge, shift in zip(box.xyxy[0], (left, top, left, top))]) for box in result.boxes]
    kept = []
    for row in sorted([confidence, *edges] for confidence, name, edges in found if name == label)[::-1]:
        # One object is seen in several of the views: its best box stands for it.
        def overlap(other):
            width = min(row[3], other[3]) - max(row[1], other[1])
            height = min(row[4], other[4]) - max(row[2], other[2])
            return max(width, 0.) * max(height, 0.) / ((row[3] - row[1]) * (row[4] - row[2]))
        if all(overlap(other) < .5 for other in kept):
            kept.append(row)
    return kept, sorted({name for _, name, _ in found})


if __name__ == "__main__":
    import cv2
    from ultralytics import YOLO
    weights, image, label = sys.argv[1:4]
    found, seen = boxes(YOLO(weights), cv2.imread(image), label)
    print(json.dumps(dict(boxes=found, seen=seen)))
