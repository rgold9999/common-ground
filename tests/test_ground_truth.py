import json

from sim.ground_truth import write_full_replay
from sim.scenarios import SCENARIOS


def test_write_full_replay_structure(tmp_path):
    for scenario in SCENARIOS.values():
        path = write_full_replay(scenario, out_dir=tmp_path)
        assert path.exists()

        lines = path.read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines]

        assert records[0]["type"] == "scenario_start"
        assert records[0]["scenario"] == scenario.name
        assert records[-1]["type"] == "scenario_end"

        snapshots = [r for r in records if r["type"] == "snapshot"]
        assert len(snapshots) > 1
        for snap in snapshots:
            assert set(snap["players"].keys()) == set(scenario.player_paths.keys())
            assert "pos" in snap["ball"]
            assert "state" in snap["ball"]

        # times are non-decreasing and within [0, duration]
        times = [r["t"] for r in records]
        assert times == sorted(times)
        assert all(0.0 <= t <= scenario.duration_s for t in times)


def test_write_full_replay_is_deterministic(tmp_path):
    scenario = SCENARIOS["1"]
    path_a = write_full_replay(scenario, out_dir=tmp_path / "a")
    path_b = write_full_replay(scenario, out_dir=tmp_path / "b")

    def strip_header(path):
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        return [r for r in records if r["type"] != "scenario_start"]

    assert strip_header(path_a) == strip_header(path_b)
