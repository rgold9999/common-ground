"""Ground truth JSONL logging.

Ground truth is the exact, true world state. It is written to its own file,
separate from any perception/detection events (sim/perception), so a
narrator or belief model can never accidentally be given it.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from sim.config import SNAPSHOT_INTERVAL_S
from sim.entities import WorldSnapshot
from sim.scenarios import Scenario

DEFAULT_RUNS_DIR = Path(__file__).resolve().parent.parent / "data" / "runs"


def _snapshot_record(snap: WorldSnapshot) -> dict:
    return {
        "t": round(snap.t, 3),
        "type": "snapshot",
        "players": {pid: list(p.pos) for pid, p in snap.players.items()},
        "ball": {
            "pos": list(snap.ball.pos),
            "state": snap.ball.state.value,
            "holder": snap.ball.holder,
            "container": snap.ball.container,
        },
    }


class GroundTruthLogger:
    """Append-only JSONL writer for one scenario run."""

    def __init__(self, scenario: Scenario, out_dir: Path | str = DEFAULT_RUNS_DIR):
        self.scenario = scenario
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%dT%H%M%S")
        self.path = out_dir / f"{scenario.name}_seed{scenario.seed}_{stamp}.jsonl"
        self._fh = open(self.path, "w", encoding="utf-8")
        self._write(
            {
                "t": 0.0,
                "type": "scenario_start",
                "scenario": scenario.name,
                "key": scenario.key,
                "seed": scenario.seed,
                "duration_s": scenario.duration_s,
            }
        )

    def _write(self, record: dict) -> None:
        self._fh.write(json.dumps(record) + "\n")

    def log_snapshot(self, snap: WorldSnapshot) -> None:
        self._write(_snapshot_record(snap))

    def log_event(self, t: float, event_type: str, **fields) -> None:
        self._write({"t": round(t, 3), "type": event_type, **fields})

    def close(self, final_t: float | None = None) -> None:
        t = self.scenario.duration_s if final_t is None else final_t
        self._write({"t": round(t, 3), "type": "scenario_end"})
        self._fh.close()

    def __enter__(self) -> "GroundTruthLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def events_due(scenario: Scenario, prev_t: float, t: float) -> list[tuple[float, str, dict]]:
    """Discrete ground-truth events whose log time falls in (prev_t, t]."""
    due: list[tuple[float, str, dict]] = []
    for pe in scenario.pass_events:
        if prev_t < pe.t_end <= t:
            due.append((pe.t_end, "pass", {"from": pe.from_id, "to": pe.to_id}))
    for fe in scenario.fake_pass_events:
        mid = (fe.t_start + fe.t_end) / 2
        if prev_t < mid <= t:
            due.append((mid, "fake_pass", {"by": fe.by_id, "toward": fe.toward_id}))
    due.sort(key=lambda item: item[0])
    return due


def write_full_replay(scenario: Scenario, out_dir: Path | str = DEFAULT_RUNS_DIR) -> Path:
    """Deterministically sample a scenario on a fixed time grid and log it.

    This does not depend on wall-clock timing or Pygame, so it is used both
    to produce real replay files and in tests to check determinism.
    """
    discrete: list[tuple[float, str, dict]] = []
    for pe in scenario.pass_events:
        discrete.append((pe.t_end, "pass", {"from": pe.from_id, "to": pe.to_id}))
    for fe in scenario.fake_pass_events:
        mid = (fe.t_start + fe.t_end) / 2
        discrete.append((mid, "fake_pass", {"by": fe.by_id, "toward": fe.toward_id}))
    discrete.sort(key=lambda item: item[0])

    n_steps = int(scenario.duration_s / SNAPSHOT_INTERVAL_S) + 1
    snapshot_times = [min(i * SNAPSHOT_INTERVAL_S, scenario.duration_s) for i in range(n_steps)]

    # Merge discrete events and periodic snapshots into one time-ordered
    # stream so the JSONL file's "t" values are always non-decreasing.
    merged: list[tuple[str, object]] = []
    di = 0
    for t in snapshot_times:
        while di < len(discrete) and discrete[di][0] <= t:
            merged.append(("event", discrete[di]))
            di += 1
        merged.append(("snapshot", t))
    while di < len(discrete):
        merged.append(("event", discrete[di]))
        di += 1

    logger = GroundTruthLogger(scenario, out_dir)
    try:
        for kind, payload in merged:
            if kind == "event":
                due_t, etype, fields = payload
                logger.log_event(due_t, etype, **fields)
            else:
                logger.log_snapshot(scenario.snapshot_at(payload))
    finally:
        logger.close()
    return logger.path
