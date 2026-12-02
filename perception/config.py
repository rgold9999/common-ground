"""Tunable constants for the virtual camera's detector noise model.

Kept in one place, same spirit as the belief model's config (sim/../belief):
tune these, don't scatter magic numbers through the detection code.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class PerceptionConfig:
    tick_interval_s: float = 0.2  # ~5 Hz camera sampling
    drop_rate: float = 0.05  # chance a visible detection is simply missed this tick
    pos_noise_std: float = 4.0  # gaussian pixel jitter std dev on reported positions
    id_swap_rate: float = 0.01  # chance, when >=2 people are visible, their labels swap this tick
    ball_conf_base: float = 0.9
    ball_conf_jitter: float = 0.08
