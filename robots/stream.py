"""Generate robot claims + ceiling-camera verification for a RobotScenario,
and a simple agree/disagree tally per robot. Mirrors perception/stream.py's
write_full_detection_replay pattern (fixed-grid, deterministic) but for the
robot-claims stream instead of the ceiling camera's own detections.
"""

from __future__ import annotations

import json
import time
from pathlib import Path as FsPath

from perception.camera import VirtualCamera
from perception.stream import make_camera

from robots.agent import RobotAgent
from robots.config import RobotPerceptionConfig
from robots.robot_scenario import RobotScenario
from robots.verify import verify_claim

DEFAULT_RUNS_DIR = FsPath(__file__).resolve().parent.parent / "data" / "runs"


def generate_robot_claims(
    rscenario: RobotScenario, config: RobotPerceptionConfig | None = None
) -> list[dict]:
    config = config or RobotPerceptionConfig()
    ceiling = VirtualCamera(make_camera())
    agents = {rid: RobotAgent(rid) for rid in rscenario.robot_paths}

    n_steps = int(rscenario.base.duration_s / config.tick_interval_s) + 1
    records: list[dict] = []
    for i in range(n_steps):
        t = min(i * config.tick_interval_s, rscenario.base.duration_s)
        snap = rscenario.base.snapshot_at(t)
        for rid, agent in agents.items():
            pos = rscenario.robot_pos(rid, t)
            facing = rscenario.robot_facing(rid, t)
            claim = agent.observe(t, pos, facing, snap)
            verification = verify_claim(claim, snap, ceiling)
            records.append(
                {
                    "t": round(t, 3),
                    "type": "robot_claim",
                    "robot_id": rid,
                    "pos": list(pos),
                    "sees_ball": claim.sees_ball,
                    "claimed_holder": claim.claimed_holder,
                    "claimed_pos": list(claim.claimed_pos) if claim.claimed_pos else None,
                    "agrees": verification["agrees"],
                    "disagreement_reason": verification["reason"],
                    "ceiling_sees_ball": verification["ceiling_sees_ball"],
                    "ceiling_holder": verification["ceiling_holder"],
                }
            )
    return records


def summarize_claims(records: list[dict]) -> dict[str, dict]:
    summary: dict[str, dict] = {}
    for r in records:
        rid = r["robot_id"]
        row = summary.setdefault(rid, {"agree": 0, "disagree": 0, "total": 0})
        row["total"] += 1
        row["agree" if r["agrees"] else "disagree"] += 1
    return summary


def write_robot_claims_replay(
    rscenario: RobotScenario,
    config: RobotPerceptionConfig | None = None,
    out_dir: FsPath | str = DEFAULT_RUNS_DIR,
) -> FsPath:
    config = config or RobotPerceptionConfig()
    records = generate_robot_claims(rscenario, config)

    out_dir = FsPath(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    path = out_dir / f"{rscenario.base.name}_robot_claims_{stamp}.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "t": 0.0,
                    "type": "robot_stream_start",
                    "scenario": rscenario.base.name,
                    "robot_ids": list(rscenario.robot_paths.keys()),
                }
            )
            + "\n"
        )
        for record in records:
            fh.write(json.dumps(record) + "\n")
        fh.write(
            json.dumps({"t": rscenario.base.duration_s, "type": "robot_stream_end"}) + "\n"
        )
    return path
