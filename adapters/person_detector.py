"""Person detection. HOGPersonDetector wraps OpenCV's built-in HOG + SVM
pedestrian detector (bundled with opencv-python, no external model
download). Anything with a compatible `detect(frame) -> list[bbox]` method
can be substituted (e.g. an ultralytics YOLO wrapper) -- downstream code
(IdentityTracker, WebcamAdapter) only depends on this interface, never on
OpenCV directly, so swapping detectors never touches them.

Note: opencv-python 5.x removed HOGDescriptor/CascadeClassifier from the
Python bindings; this needs opencv-python==4.10.0.84 (pinned in
requirements.txt).
"""

from __future__ import annotations

import cv2
import numpy as np


class HOGPersonDetector:
    def __init__(self):
        self._hog = cv2.HOGDescriptor()
        self._hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame_bgr: np.ndarray) -> list[tuple[float, float, float, float]]:
        """Returns a list of (x, y, w, h) bounding boxes in pixel coordinates."""
        boxes, _weights = self._hog.detectMultiScale(frame_bgr, winStride=(8, 8))
        return [(float(x), float(y), float(w), float(h)) for (x, y, w, h) in boxes]
