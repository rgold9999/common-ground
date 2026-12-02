"""Detector imperfection: dropped detections, positional jitter, rare ID swaps.

All randomness goes through one seeded RNG so a run is fully reproducible
from (scenario seed, config).
"""

from __future__ import annotations

import random

from perception.config import PerceptionConfig


class DetectionNoiser:
    def __init__(self, seed: int, config: PerceptionConfig):
        self.rng = random.Random(seed)
        self.config = config

    def jitter(self, pos: tuple[float, float]) -> tuple[float, float]:
        if self.config.pos_noise_std <= 0:
            return pos
        return (
            pos[0] + self.rng.gauss(0, self.config.pos_noise_std),
            pos[1] + self.rng.gauss(0, self.config.pos_noise_std),
        )

    def should_drop(self) -> bool:
        return self.rng.random() < self.config.drop_rate

    def ball_confidence(self) -> float:
        spread = self.rng.uniform(-self.config.ball_conf_jitter, self.config.ball_conf_jitter)
        return round(max(0.0, min(1.0, self.config.ball_conf_base + spread)), 3)

    def maybe_swap_labels(self, visible_ids: list[str]) -> dict[str, str]:
        """Return an id -> reported_id map; usually identity, rarely one swap."""
        mapping = {pid: pid for pid in visible_ids}
        if len(visible_ids) >= 2 and self.rng.random() < self.config.id_swap_rate:
            a, b = self.rng.sample(visible_ids, 2)
            mapping[a], mapping[b] = b, a
        return mapping
