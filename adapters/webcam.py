"""Real-camera adapter producing the exact same detection event schema as
perception/stream.py's simulated DetectionStream (ball_seen/ball_lost/
person_pos/person_left_view). Belief and the narrator never need to know
or care whether events came from the Pygame simulation or a real camera.

This module only processes frames you hand it (process_frame); it never
opens a camera itself. Wiring up an actual cv2.VideoCapture is a separate,
tiny script (adapters/run_webcam.py) left for when a real camera and ball
are available to calibrate against.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from adapters.ball_detector import ColorBallDetector
from adapters.config import WebcamConfig
from adapters.identity_tracker import IdentityTracker
from adapters.person_detector import HOGPersonDetector


class BallDetectorProtocol(Protocol):
    def detect(self, frame_bgr: np.ndarray) -> tuple[float, float, float, float] | None: ...


class PersonDetectorProtocol(Protocol):
    def detect(self, frame_bgr: np.ndarray) -> list[tuple[float, float, float, float]]: ...


class WebcamAdapter:
    def __init__(
        self,
        config: WebcamConfig | None = None,
        ball_detector: BallDetectorProtocol | None = None,
        person_detector: PersonDetectorProtocol | None = None,
        tracker: IdentityTracker | None = None,
    ):
        self.config = config or WebcamConfig()
        self.ball_detector = ball_detector or ColorBallDetector(self.config)
        self.person_detector = person_detector or HOGPersonDetector()
        self.tracker = tracker or IdentityTracker(self.config)
        self._prev_visible_labels: set[str] = set()
        self._prev_ball_visible = False
        self._last_holder_guess: str | None = None

    def process_frame(self, t: float, frame_bgr: np.ndarray) -> list[dict]:
        events: list[dict] = []
        source = self.config.source_id

        boxes = self.person_detector.detect(frame_bgr)
        centers = [(x + w / 2.0, y + h / 2.0) for (x, y, w, h) in boxes]
        tracked = self.tracker.update(centers)

        for label, pos in tracked.items():
            events.append(
                {
                    "t": round(t, 3),
                    "source": source,
                    "type": "person_pos",
                    "id": label,
                    "pos": [pos[0], pos[1]],
                }
            )
        for label in self._prev_visible_labels - set(tracked.keys()):
            events.append(
                {"t": round(t, 3), "source": source, "type": "person_left_view", "id": label}
            )
        self._prev_visible_labels = set(tracked.keys())

        ball = self.ball_detector.detect(frame_bgr)
        if ball is not None:
            x, y, _radius, confidence = ball
            # Best-effort holder guess: whichever tracked person is closest
            # to the ball. No occlusion/possession reasoning here -- that
            # stays the belief model's job once these events reach it.
            holder = None
            if tracked:
                holder = min(
                    tracked, key=lambda label: (tracked[label][0] - x) ** 2 + (tracked[label][1] - y) ** 2
                )
            self._last_holder_guess = holder
            events.append(
                {
                    "t": round(t, 3),
                    "source": source,
                    "type": "ball_seen",
                    "holder": holder,
                    "pos": [x, y],
                    "conf": round(confidence, 3),
                }
            )
        elif self._prev_ball_visible:
            events.append(
                {
                    "t": round(t, 3),
                    "source": source,
                    "type": "ball_lost",
                    "last_holder": self._last_holder_guess,
                }
            )
        self._prev_ball_visible = ball is not None

        return events
