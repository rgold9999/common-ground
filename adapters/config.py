"""Tunable constants for the webcam adapter. Recalibrate hsv_lower/upper
for your actual ball's color under your actual lighting before a live demo
-- these defaults target a bright orange/yellow ball and will need tuning.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class WebcamConfig:
    source_id: str = "webcam0"
    hsv_lower: tuple[int, int, int] = (15, 150, 150)
    hsv_upper: tuple[int, int, int] = (35, 255, 255)
    min_ball_radius_px: float = 5.0
    identity_match_radius_px: float = 80.0  # max frame-to-frame jump to keep the same label
    max_labels: int = 3  # P1, P2, P3
