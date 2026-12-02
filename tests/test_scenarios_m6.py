from sim.config import CONTAINERS
from sim.entities import BallState
from sim.scenarios import scenario_concealed_ball, scenario_exit_reenter, scenario_hidden_container


def test_concealed_ball_hides_without_changing_holder():
    s = scenario_concealed_ball()
    before = s.ball_at(2.0)
    during = s.ball_at(8.0)
    after = s.ball_at(16.0)

    assert before.state == BallState.HELD_VISIBLE and before.holder == "P1"
    assert during.state == BallState.HELD_CONCEALED and during.holder == "P1"
    assert after.state == BallState.HELD_VISIBLE and after.holder == "P1"
    # concealed ball stays with the holder's body, it doesn't teleport
    assert during.pos == s.player_pos("P1", 8.0)


def test_hidden_container_has_no_holder_then_is_retrieved():
    s = scenario_hidden_container()
    backpack = CONTAINERS[0]

    before = s.ball_at(2.0)
    during = s.ball_at(9.0)
    after = s.ball_at(18.0)

    assert before.holder == "P1"
    assert during.state == BallState.HIDDEN_CONTAINER
    assert during.holder is None
    assert during.container == backpack["name"]
    assert during.pos == backpack["pos"]

    assert after.state == BallState.HELD_VISIBLE
    assert after.holder == "P2"  # retrieved by P2, not the original holder P1


def test_exit_reenter_path_goes_far_from_start_and_back():
    s = scenario_exit_reenter()
    start_pos = s.player_pos("P1", 0.0)
    far_pos = s.player_pos("P1", 10.0)
    end_pos = s.player_pos("P1", s.duration_s)

    def dist(a, b):
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

    assert dist(start_pos, far_pos) > 400
    assert dist(start_pos, end_pos) < 1.0
    # the ball travels with P1 throughout (no pass in this scenario)
    assert s.ball_at(10.0).holder == "P1"
