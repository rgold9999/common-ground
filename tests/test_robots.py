import json

from sim.entities import BallSnapshot, BallState, PlayerSnapshot, WorldSnapshot

from perception.camera import VirtualCamera
from perception.stream import make_camera

from robots.agent import RobotAgent
from robots.path import facing_deg_at, pos_at
from robots.robot_scenario import build_demo_robot_scenario
from robots.stream import generate_robot_claims, summarize_claims, write_robot_claims_replay
from robots.verify import verify_claim


def _snap(ball_pos, holder, state=BallState.HELD_VISIBLE):
    return WorldSnapshot(
        t=0.0,
        players={
            "P1": PlayerSnapshot("P1", ball_pos if holder == "P1" else (900.0, 900.0)),
            "P2": PlayerSnapshot("P2", (10.0, 10.0)),
            "P3": PlayerSnapshot("P3", (20.0, 20.0)),
        },
        ball=BallSnapshot(pos=ball_pos, state=state, holder=holder),
    )


def test_pos_at_interpolates_linearly():
    path = [(0.0, (0.0, 0.0)), (10.0, (100.0, 0.0))]
    assert pos_at(path, 5.0) == (50.0, 0.0)
    assert pos_at(path, -1.0) == (0.0, 0.0)
    assert pos_at(path, 100.0) == (100.0, 0.0)


def test_facing_deg_follows_direction_of_travel():
    path = [(0.0, (0.0, 0.0)), (10.0, (100.0, 0.0))]  # moving due "east" (+x)
    heading = facing_deg_at(path, 5.0, duration_s=10.0)
    assert abs(heading - 0.0) < 1.0


def test_facing_deg_defaults_to_south_when_stationary():
    path = [(0.0, (50.0, 50.0))]
    heading = facing_deg_at(path, 5.0, duration_s=10.0)
    assert heading == 90.0


def test_robot_agent_sees_ball_when_facing_it_nearby():
    agent = RobotAgent("R1")
    snap = _snap(ball_pos=(100.0, 100.0), holder="P1")
    claim = agent.observe(t=0.0, pos=(100.0, 50.0), facing_deg=90.0, snap=snap)
    assert claim.sees_ball is True
    assert claim.claimed_holder == "P1"


def test_robot_agent_does_not_see_ball_when_facing_away():
    agent = RobotAgent("R1")
    snap = _snap(ball_pos=(100.0, 100.0), holder="P1")
    claim = agent.observe(t=0.0, pos=(100.0, 50.0), facing_deg=270.0, snap=snap)  # facing "north"
    assert claim.sees_ball is False
    assert claim.claimed_holder is None


def test_robot_agent_does_not_see_ball_beyond_range():
    agent = RobotAgent("R1")
    snap = _snap(ball_pos=(100.0, 1000.0), holder="P1")
    claim = agent.observe(t=0.0, pos=(100.0, 50.0), facing_deg=90.0, snap=snap)
    assert claim.sees_ball is False


def test_verify_claim_agrees_when_both_see_same_holder():
    ceiling = VirtualCamera(make_camera())
    snap = _snap(ball_pos=(500.0, 300.0), holder="P1")
    snap = WorldSnapshot(
        t=0.0,
        players={
            "P1": PlayerSnapshot("P1", (500.0, 300.0)),
            "P2": PlayerSnapshot("P2", (10.0, 10.0)),
            "P3": PlayerSnapshot("P3", (20.0, 20.0)),
        },
        ball=BallSnapshot(pos=(500.0, 300.0), state=BallState.HELD_VISIBLE, holder="P1"),
    )
    agent = RobotAgent("R1")
    claim = agent.observe(t=0.0, pos=(500.0, 250.0), facing_deg=90.0, snap=snap)
    result = verify_claim(claim, snap, ceiling)
    assert result["agrees"] is True


def test_verify_claim_flags_visibility_mismatch_when_robot_sees_but_ceiling_doesnt():
    ceiling = VirtualCamera(make_camera())
    snap = WorldSnapshot(
        t=0.0,
        players={
            "P1": PlayerSnapshot("P1", (500.0, 300.0)),
            "P2": PlayerSnapshot("P2", (10.0, 10.0)),
            "P3": PlayerSnapshot("P3", (20.0, 20.0)),
        },
        ball=BallSnapshot(pos=(500.0, 300.0), state=BallState.HELD_CONCEALED, holder="P1"),
    )
    agent = RobotAgent("R1")
    # a robot's claim is hand-crafted here to simulate a (hypothetical) sensor
    # that wrongly reports seeing a concealed ball, to exercise the mismatch path
    from robots.agent import RobotClaim

    claim = RobotClaim(
        t=0.0, robot_id="R1", pos=(500.0, 250.0), facing_deg=90.0,
        sees_ball=True, claimed_holder="P1", claimed_pos=(500.0, 300.0),
    )
    result = verify_claim(claim, snap, ceiling)
    assert result["agrees"] is False
    assert result["reason"] == "visibility_mismatch"


def test_generate_robot_claims_structure_and_schema():
    rscenario = build_demo_robot_scenario()
    records = generate_robot_claims(rscenario)
    assert len(records) > 0
    assert {r["robot_id"] for r in records} == {"R1", "R2"}
    for r in records:
        assert r["type"] == "robot_claim"
        assert isinstance(r["agrees"], bool)
        assert "claimed_holder" in r


def test_summarize_claims_counts_add_up():
    rscenario = build_demo_robot_scenario()
    records = generate_robot_claims(rscenario)
    summary = summarize_claims(records)
    assert set(summary.keys()) == {"R1", "R2"}
    for rid, row in summary.items():
        assert row["agree"] + row["disagree"] == row["total"]
        assert row["total"] > 0


def test_write_robot_claims_replay_structure(tmp_path):
    rscenario = build_demo_robot_scenario()
    path = write_robot_claims_replay(rscenario, out_dir=tmp_path)
    assert path.exists()
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert lines[0]["type"] == "robot_stream_start"
    assert lines[-1]["type"] == "robot_stream_end"
    claim_lines = [line for line in lines if line["type"] == "robot_claim"]
    assert len(claim_lines) > 0
