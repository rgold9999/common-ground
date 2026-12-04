from sim.entities import BallState
from sim.scenarios import scenario_fake_pass, scenario_simple_passes, scenario_walk_behind


def test_determinism_same_scenario_same_snapshots():
    s1 = scenario_simple_passes()
    s2 = scenario_simple_passes()
    for t in [0.0, 1.0, 3.25, 7.25, 11.25, 20.0, 23.9]:
        snap1 = s1.snapshot_at(t)
        snap2 = s2.snapshot_at(t)
        assert snap1.ball.pos == snap2.ball.pos
        assert snap1.ball.holder == snap2.ball.holder
        assert snap1.ball.state == snap2.ball.state
        for pid in snap1.players:
            assert snap1.players[pid].pos == snap2.players[pid].pos


def test_simple_passes_holder_changes():
    s = scenario_simple_passes()
    assert s.ball_at(0.0).holder == "P1"
    assert s.ball_at(0.0).state == BallState.HELD_VISIBLE

    mid_flight = s.ball_at(3.25)
    assert mid_flight.state == BallState.IN_FLIGHT
    assert mid_flight.holder is None

    # schedule: P1->P2 at 3-3.5, P2->P3 at 6-6.5, P3->P1 at 9-9.5, repeating
    assert s.ball_at(3.5).holder == "P2"
    assert s.ball_at(5.9).holder == "P2"
    assert s.ball_at(6.5).holder == "P3"
    assert s.ball_at(9.5).holder == "P1"


def test_in_flight_position_is_between_endpoints():
    s = scenario_simple_passes()
    p1_pos = s.player_pos("P1", 3.0)
    p2_pos = s.player_pos("P2", 3.5)
    mid = s.ball_at(3.25).pos
    assert min(p1_pos[0], p2_pos[0]) <= mid[0] <= max(p1_pos[0], p2_pos[0])


def test_fake_pass_nudge_never_transfers_holder():
    # fake_pass now has real passes too, so only check that the fake-out
    # nudge windows specifically never change who holds the ball
    s = scenario_fake_pass()
    for t in [7.0, 7.2, 7.4, 7.6, 7.8]:
        ball = s.ball_at(t)
        assert ball.holder == "P3"
        assert ball.state == BallState.HELD_VISIBLE
    for t in [16.0, 16.2, 16.4, 16.6, 16.8]:
        ball = s.ball_at(t)
        assert ball.holder == "P3"
        assert ball.state == BallState.HELD_VISIBLE
    for t in [25.0, 25.2, 25.4, 25.6, 25.8]:
        ball = s.ball_at(t)
        assert ball.holder == "P3"
        assert ball.state == BallState.HELD_VISIBLE


def test_fake_pass_real_passes_do_transfer_holder():
    # 3 laps of P1->P2->P3->P1 at a 3s cadence (schedule: PassEvent starts
    # at 3, 6, 9, 12, ... 27)
    s = scenario_fake_pass()
    assert s.ball_at(0.0).holder == "P1"
    assert s.ball_at(4.0).holder == "P2"
    assert s.ball_at(8.0).holder == "P3"
    assert s.ball_at(10.0).holder == "P1"
    assert s.ball_at(13.0).holder == "P2"
    assert s.ball_at(17.0).holder == "P3"
    assert s.ball_at(20.0).holder == "P1"


def test_walk_behind_crosses_pillar_x_range():
    s = scenario_walk_behind()
    xs = [s.player_pos("P1", t)[0] for t in [0.0, 5.0, 8.0, 12.0, 20.0]]
    assert xs == sorted(xs)  # monotonically moves right
    assert xs[0] < 460
    assert xs[-1] > 520
    # at t=8 P1 should be within or past the pillar's x-span [460, 520]
    assert s.player_pos("P1", 8.0)[0] >= 460
