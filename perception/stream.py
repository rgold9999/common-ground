"""Detection event stream: the output of the virtual camera.

Event schema (one JSON object per line in replays), matching the brief:
  {"t":.., "source":"cam0", "type":"ball_seen", "holder":.., "pos":[x,y], "conf":..}
  {"t":.., "source":"cam0", "type":"ball_lost", "last_holder":..}
  {"t":.., "source":"cam0", "type":"person_pos", "id":.., "pos":[x,y]}
  {"t":.., "source":"cam0", "type":"person_left_view", "id":..}

"_seen"/"_pos" are continuous updates, each independently subject to
drop_rate (a frame the detector simply misses). "_lost"/"_left_view" are
edge events driven by the true visibility signal, so they always fire
exactly once per visible-to-not-visible transition.

This is the ONLY thing downstream consumers (belief model, narrator) ever
see. Ground truth (sim/ground_truth.py) is written to a separate file and
must never be passed to the narrator.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

from sim.config import CAMERA_FACING_DEG, CAMERA_FOV_DEG, CAMERA_POS, CAMERA_RANGE
from sim.entities import Camera, WorldSnapshot
from sim.scenarios import Scenario

from perception.camera import VirtualCamera
from perception.config import PerceptionConfig
from perception.noise import DetectionNoiser

DEFAULT_RUNS_DIR = Path(__file__).resolve().parent.parent / "data" / "runs"
SOURCE_ID = "cam0"


def make_camera() -> Camera:
    return Camera(
        pos=CAMERA_POS, facing_deg=CAMERA_FACING_DEG, fov_deg=CAMERA_FOV_DEG, range=CAMERA_RANGE
    )


class DetectionStream:
    """Stateful generator of one tick's detection events.

    camera/source_id default to the single fixed camera (make_camera(),
    "cam0") that every pre-multi-agent scenario and test was built
    against -- passing a different Camera (e.g. one of
    sim.config.MULTI_CAMERAS) gives an independent agent its own vantage
    point and its own tag on every event it emits, with no other change
    in behavior.
    """

    def __init__(
        self,
        seed: int,
        config: PerceptionConfig | None = None,
        camera: Camera | None = None,
        source_id: str = SOURCE_ID,
    ):
        self.config = config or PerceptionConfig()
        self.noiser = DetectionNoiser(seed, self.config)
        self.cam = VirtualCamera(camera or make_camera())
        self.source_id = source_id
        self._prev_player_visible: dict[str, bool] = {}
        self._prev_ball_visible = False
        self._last_reported_holder: str | None = None

    def tick(self, t: float, snap: WorldSnapshot) -> list[dict]:
        events: list[dict] = []
        visible_players = self.cam.visible_players(snap)
        visible_ids = sorted(pid for pid, v in visible_players.items() if v)
        label_map = self.noiser.maybe_swap_labels(visible_ids)

        for pid in snap.players:
            player = snap.players[pid]
            now_visible = visible_players[pid]
            was_visible = self._prev_player_visible.get(pid, False)

            if now_visible:
                if not self.noiser.should_drop():
                    events.append(
                        {
                            "t": round(t, 3),
                            "source": self.source_id,
                            "type": "person_pos",
                            "id": label_map.get(pid, pid),
                            "pos": list(self.noiser.jitter(player.pos)),
                        }
                    )
            elif was_visible:
                events.append(
                    {
                        "t": round(t, 3),
                        "source": self.source_id,
                        "type": "person_left_view",
                        "id": pid,
                    }
                )
            self._prev_player_visible[pid] = now_visible

        ball_visible = self.cam.ball_visible(snap, visible_players)
        if ball_visible:
            holder = snap.ball.holder
            reported_holder = label_map.get(holder, holder) if holder else None
            if reported_holder is not None:
                self._last_reported_holder = reported_holder
            if not self.noiser.should_drop():
                events.append(
                    {
                        "t": round(t, 3),
                        "source": self.source_id,
                        "type": "ball_seen",
                        "holder": reported_holder,
                        "pos": list(self.noiser.jitter(snap.ball.pos)),
                        "conf": self.noiser.ball_confidence(),
                    }
                )
        elif self._prev_ball_visible:
            events.append(
                {
                    "t": round(t, 3),
                    "source": self.source_id,
                    "type": "ball_lost",
                    "last_holder": self._last_reported_holder,
                }
            )
        self._prev_ball_visible = ball_visible

        return events


class DetectionLogger:
    """Append-only JSONL writer for one scenario's detection stream."""

    def __init__(
        self,
        scenario: Scenario,
        config: PerceptionConfig,
        out_dir: Path | str = DEFAULT_RUNS_DIR,
    ):
        self.scenario = scenario
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%dT%H%M%S")
        self.path = out_dir / f"{scenario.name}_detections_seed{scenario.seed}_{stamp}.jsonl"
        self._fh = open(self.path, "w", encoding="utf-8")
        self._write(
            {
                "t": 0.0,
                "type": "stream_start",
                "source": SOURCE_ID,
                "scenario": scenario.name,
                "config": asdict(config),
            }
        )

    def _write(self, record: dict) -> None:
        self._fh.write(json.dumps(record) + "\n")

    def log(self, event: dict) -> None:
        self._write(event)

    def close(self, final_t: float) -> None:
        self._write({"t": round(final_t, 3), "type": "stream_end"})
        self._fh.close()

    def __enter__(self) -> "DetectionLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(self.scenario.duration_s)


def write_full_detection_replay(
    scenario: Scenario,
    config: PerceptionConfig | None = None,
    seed: int | None = None,
    out_dir: Path | str = DEFAULT_RUNS_DIR,
) -> Path:
    """Deterministically sample a scenario's detections on a fixed time grid."""
    config = config or PerceptionConfig()
    seed = scenario.seed if seed is None else seed
    stream = DetectionStream(seed, config)
    logger = DetectionLogger(scenario, config, out_dir)
    try:
        n_steps = int(scenario.duration_s / config.tick_interval_s) + 1
        for i in range(n_steps):
            t = min(i * config.tick_interval_s, scenario.duration_s)
            snap = scenario.snapshot_at(t)
            for event in stream.tick(t, snap):
                logger.log(event)
    finally:
        logger.close(scenario.duration_s)
    return logger.path
