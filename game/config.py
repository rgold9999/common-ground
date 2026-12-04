from dataclasses import dataclass


@dataclass(frozen=True)
class GameConfig:
    pause_min_frac: float = 0.2  # earliest a round can pause, as a fraction of scenario duration
    pause_max_frac: float = 0.85  # latest a round can pause
    max_flight_rejection_attempts: int = 20  # retries to avoid pausing mid-flight (ambiguous reveal)
    # a round must show at least this many completed ball movements before
    # it's allowed to auto-pause, even if that pushes the pause later than
    # pause_min_frac would otherwise allow (only applies up to however many
    # passes the scenario actually has scripted)
    min_pass_events_before_pause: int = 12
