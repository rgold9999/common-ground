import cv2
import numpy as np

from adapters.ball_detector import ColorBallDetector
from adapters.config import WebcamConfig
from adapters.identity_tracker import IdentityTracker
from adapters.person_detector import HOGPersonDetector
from adapters.webcam import WebcamAdapter


def _frame_with_ball(center, radius, hsv=(25, 200, 200), size=(300, 400)):
    frame = np.zeros((*size, 3), dtype=np.uint8)
    bgr = cv2.cvtColor(np.uint8([[hsv]]), cv2.COLOR_HSV2BGR)[0][0].tolist()
    cv2.circle(frame, center, radius, bgr, thickness=-1)
    return frame


def test_color_ball_detector_finds_matching_circle():
    detector = ColorBallDetector()
    frame = _frame_with_ball(center=(150, 120), radius=20)
    result = detector.detect(frame)
    assert result is not None
    x, y, radius, confidence = result
    assert abs(x - 150) < 3
    assert abs(y - 120) < 3
    assert abs(radius - 20) < 3
    assert confidence > 0.8


def test_color_ball_detector_returns_none_on_blank_frame():
    detector = ColorBallDetector()
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    assert detector.detect(frame) is None


def test_color_ball_detector_ignores_tiny_specks():
    config = WebcamConfig(min_ball_radius_px=10.0)
    detector = ColorBallDetector(config)
    frame = _frame_with_ball(center=(150, 120), radius=3)
    assert detector.detect(frame) is None


def test_identity_tracker_keeps_label_on_small_movement():
    tracker = IdentityTracker()
    first = tracker.update([(100.0, 100.0)])
    assert first == {"P1": (100.0, 100.0)}
    second = tracker.update([(110.0, 105.0)])  # small jump, same person
    assert second == {"P1": (110.0, 105.0)}


def test_identity_tracker_assigns_new_label_to_new_detection():
    tracker = IdentityTracker()
    tracker.update([(100.0, 100.0)])
    result = tracker.update([(100.0, 100.0), (500.0, 500.0)])
    assert result["P1"] == (100.0, 100.0)
    assert result["P2"] == (500.0, 500.0)


def test_identity_tracker_drops_label_when_detection_disappears():
    tracker = IdentityTracker()
    tracker.update([(100.0, 100.0), (500.0, 500.0)])
    result = tracker.update([(100.0, 100.0)])
    assert "P1" in result
    assert "P2" not in result


def test_hog_person_detector_runs_without_error_on_blank_frame():
    # Not asserting detection accuracy (that's OpenCV's own trained model,
    # not our logic) -- just that this pinned opencv-python version still
    # exposes the HOGDescriptor API our code depends on.
    detector = HOGPersonDetector()
    frame = np.zeros((128, 128, 3), dtype=np.uint8)
    boxes = detector.detect(frame)
    assert isinstance(boxes, list)


class _FakeBallDetector:
    def __init__(self, results):
        self._results = iter(results)

    def detect(self, frame_bgr):
        return next(self._results)


class _FakePersonDetector:
    def __init__(self, results):
        self._results = iter(results)

    def detect(self, frame_bgr):
        return next(self._results)


def test_webcam_adapter_emits_schema_matching_simulated_stream():
    ball_results = [(100.0, 100.0, 10.0, 0.9), (100.0, 100.0, 10.0, 0.9), None]
    person_results = [
        [(90.0, 80.0, 20.0, 40.0)],  # one person near the ball
        [(90.0, 80.0, 20.0, 40.0)],
        [],
    ]
    adapter = WebcamAdapter(
        ball_detector=_FakeBallDetector(ball_results),
        person_detector=_FakePersonDetector(person_results),
    )

    frame = np.zeros((10, 10, 3), dtype=np.uint8)
    events_t0 = adapter.process_frame(0.0, frame)
    ball_seen = [e for e in events_t0 if e["type"] == "ball_seen"][0]
    assert ball_seen["holder"] == "P1"
    assert ball_seen["pos"] == [100.0, 100.0]
    assert ball_seen["conf"] == 0.9
    person_pos = [e for e in events_t0 if e["type"] == "person_pos"][0]
    assert person_pos["id"] == "P1"

    events_t1 = adapter.process_frame(0.2, frame)
    assert any(e["type"] == "ball_seen" for e in events_t1)

    # ball disappears and the person leaves view in the same frame
    events_t2 = adapter.process_frame(0.4, frame)
    types_t2 = {e["type"] for e in events_t2}
    assert "ball_lost" in types_t2
    assert "person_left_view" in types_t2
    ball_lost = [e for e in events_t2 if e["type"] == "ball_lost"][0]
    assert ball_lost["last_holder"] == "P1"
