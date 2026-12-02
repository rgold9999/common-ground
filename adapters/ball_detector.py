"""HSV color-threshold ball detector. Pure OpenCV, deterministic, no ML
model and no camera needed to test it -- a synthetic frame with a drawn
circle in the target color range is enough.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from adapters.config import WebcamConfig


class ColorBallDetector:
    def __init__(self, config: WebcamConfig | None = None):
        self.config = config or WebcamConfig()

    def detect(self, frame_bgr: np.ndarray) -> tuple[float, float, float, float] | None:
        """Returns (x, y, radius, confidence) in pixel coordinates, or None."""
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(self.config.hsv_lower), np.array(self.config.hsv_upper))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        largest = max(contours, key=cv2.contourArea)
        (x, y), radius = cv2.minEnclosingCircle(largest)
        if radius < self.config.min_ball_radius_px:
            return None

        # Circularity as a simple, honest confidence proxy: how much of the
        # enclosing circle the contour's actual area fills. A clean, fully
        # round blob scores near 1.0; a ragged/partial one scores lower.
        contour_area = cv2.contourArea(largest)
        circle_area = math.pi * radius * radius
        confidence = min(1.0, contour_area / circle_area) if circle_area > 0 else 0.0

        return (float(x), float(y), float(radius), float(confidence))
