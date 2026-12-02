"""Assigns stable labels (P1, P2, P3) to detected person positions across
frames via simple nearest-neighbor matching. Deliberately simple -- no
re-identification, no appearance model, greedy label-then-detection
matching in whatever order labels were first seen. Good enough for a few
people in a small room; a real tracker (e.g. SORT/ByteTrack) is the
obvious next step if this proves too flaky live.
"""

from __future__ import annotations

import math

from adapters.config import WebcamConfig


class IdentityTracker:
    def __init__(self, config: WebcamConfig | None = None):
        self.config = config or WebcamConfig()
        self.labels = [f"P{i + 1}" for i in range(self.config.max_labels)]
        self.positions: dict[str, tuple[float, float]] = {}

    def update(self, detections: list[tuple[float, float]]) -> dict[str, tuple[float, float]]:
        """detections: this frame's (x, y) person centers. Returns label ->
        pos for every label matched this frame. A label not matched this
        frame is dropped from the return (so the caller can emit
        person_left_view for it) but its last known position is kept
        in self.positions in case it's who a reappearing detection matches."""
        unmatched = list(detections)
        matched: dict[str, tuple[float, float]] = {}

        for label, last_pos in list(self.positions.items()):
            if not unmatched:
                break
            nearest = min(
                unmatched, key=lambda d: math.hypot(d[0] - last_pos[0], d[1] - last_pos[1])
            )
            if math.hypot(nearest[0] - last_pos[0], nearest[1] - last_pos[1]) <= (
                self.config.identity_match_radius_px
            ):
                matched[label] = nearest
                unmatched.remove(nearest)

        unused_labels = [label for label in self.labels if label not in matched]
        for det in unmatched:
            if not unused_labels:
                break
            matched[unused_labels.pop(0)] = det

        self.positions = matched
        return matched
