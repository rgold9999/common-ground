from sim.config import CONTAINERS
from sim.entities import BallState
from sim.scenarios import scenario_concealed_ball, scenario_exit_reenter, scenario_hidden_container


def test_concealed_ball_hides_without_changing_holder():
    # two conceal/reveal cycles: 5-11 concealed, 11-15 visible, 15-21 concealed again
    s = scenario_concealed_ball()
    before = s.ball_at(2.0)
    during_first = s.ball_at(8.0)
    between_cycles = s.ball_at(13.0)
    during_second = s.ball_at(18.0)
    after = s.ball_at(24.0)

    assert before.state == BallState.HELD_VISIBLE and before.holder == "P1"
    assert during_first.state == BallState.HELD_CONCEALED and during_first.holder == "P1"
    assert between_cycles.state == BallState.HELD_VISIBLE and between_cycles.holder == "P1"
    assert during_second.state == BallState.HELD_CONCEALED and during_second.holder == "P1"
    assert after.state == BallState.HELD_VISIBLE and after.holder == "P1"
    # concealed ball stays with the holder's body, it doesn't teleport
    assert during_first.pos == s.player_pos("P1", 8.0)


def test_hidden_container_has_no_holder_then_is_retrieved():
    # two hide/retrieve cycles: hidden 5-14 (P2 retrieves), visible 14-16,
    # hidden again 16-25 (P3 retrieves), visible 25-30
    s = scenario_hidden_container()
    backpack = CONTAINERS[0]

    before = s.ball_at(2.0)
    during_first = s.ball_at(9.0)
    between_cycles = s.ball_at(15.0)
    during_second = s.ball_at(20.0)
    after = s.ball_at(27.0)

    assert before.holder == "P1"
    assert during_first.state == BallState.HIDDEN_CONTAINER
    assert during_first.holder is None
    assert during_first.container == backpack["name"]
    assert during_first.pos == backpack["pos"]

    assert between_cycles.state == BallState.HELD_VISIBLE
    assert between_cycles.holder == "P2"

    assert during_second.state == BallState.HIDDEN_CONTAINER
    assert during_second.holder is None

    assert after.state == BallState.HELD_VISIBLE
    assert after.holder == "P3"  # second retrieval, by a different player than P1 or P2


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
