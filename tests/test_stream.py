import json

from sim.scenarios import SCENARIOS, scenario_simple_passes, scenario_walk_behind

from perception.config import PerceptionConfig
from perception.stream import DetectionStream, write_full_detection_replay

NOISELESS = PerceptionConfig(drop_rate=0.0, pos_noise_std=0.0, id_swap_rate=0.0)


def test_noiseless_tick_matches_ground_truth_schema():
    s = scenario_simple_passes()
    stream = DetectionStream(seed=1, config=NOISELESS)
    events = stream.tick(0.0, s.snapshot_at(0.0))

    person_events = [e for e in events if e["type"] == "person_pos"]
    ball_events = [e for e in events if e["type"] == "ball_seen"]
    assert {e["id"] for e in person_events} == {"P1", "P2", "P3"}
    assert len(ball_events) == 1
    assert ball_events[0]["holder"] == "P1"
    assert ball_events[0]["pos"] == list(s.snapshot_at(0.0).ball.pos)
    assert 0.0 <= ball_events[0]["conf"] <= 1.0


def test_no_left_view_while_continuously_visible():
    s = scenario_simple_passes()
    stream = DetectionStream(seed=1, config=NOISELESS)
    seen_snap = s.snapshot_at(0.0)

    for _ in range(3):
        events = stream.tick(0.0, seen_snap)
        assert sum(1 for e in events if e["type"] == "person_left_view") == 0


def test_left_view_fires_exactly_once_per_occlusion():
    s = scenario_walk_behind()
    stream = DetectionStream(seed=2, config=NOISELESS)
    left_view_events = []
    n_steps = int(s.duration_s / NOISELESS.tick_interval_s) + 1
    for i in range(n_steps):
        t = min(i * NOISELESS.tick_interval_s, s.duration_s)
        for event in stream.tick(t, s.snapshot_at(t)):
            if event["type"] == "person_left_view" and event["id"] == "P1":
                left_view_events.append(event)
    # P1 walks behind the pillar exactly once, so exactly one left_view edge
    assert len(left_view_events) == 1


def test_determinism_with_noise_enabled():
    s = scenario_simple_passes()
    noisy_config = PerceptionConfig(drop_rate=0.2, pos_noise_std=5.0, id_swap_rate=0.1)

    def run():
        stream = DetectionStream(seed=42, config=noisy_config)
        all_events = []
        for i in range(60):
            t = i * noisy_config.tick_interval_s
            all_events.extend(stream.tick(t, s.snapshot_at(t)))
        return all_events

    assert run() == run()


def test_write_full_detection_replay_structure(tmp_path):
    for scenario in SCENARIOS.values():
        path = write_full_detection_replay(scenario, out_dir=tmp_path)
        assert path.exists()

        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        assert records[0]["type"] == "stream_start"
        assert records[-1]["type"] == "stream_end"

        allowed_types = {
            "stream_start",
            "stream_end",
            "ball_seen",
            "ball_lost",
            "person_pos",
            "person_left_view",
        }
        assert all(r["type"] in allowed_types for r in records)

        times = [r["t"] for r in records]
        assert times == sorted(times)

        for r in records:
            if r["type"] == "ball_seen":
                assert "holder" in r and "pos" in r and "conf" in r
            if r["type"] == "person_pos":
                assert "id" in r and "pos" in r
