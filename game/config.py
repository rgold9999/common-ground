from dataclasses import dataclass


@dataclass(frozen=True)
class GameConfig:
    pause_min_frac: float = 0.2  # earliest a round can pause, as a fraction of scenario duration
    pause_max_frac: float = 0.85  # latest a round can pause
    max_flight_rejection_attempts: int = 20  # retries to avoid pausing mid-flight (ambiguous reveal)
