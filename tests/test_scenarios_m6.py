import itertools
import math

from sim.config import CONTAINERS, PLAYER_RADIUS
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
    # an opening lap of real passes (t=3-9.5) plays out first; then two
    # hide/retrieve cycles: hidden 15-24 (P2 retrieves), visible 24-26,
    # hidden again 26-35 (P3 retrieves), visible 35-40
    s = scenario_hidden_container()
    backpack = CONTAINERS[0]

    before = s.ball_at(1.0)
    during_first = s.ball_at(18.0)
    between_cycles = s.ball_at(25.0)
    during_second = s.ball_at(30.0)
    after = s.ball_at(37.0)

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
    # an opening lap of real passes settles back on P1 well before this point,
    # which is the one who then carries the ball out of frame and back
    assert s.ball_at(10.0).holder == "P1"


def test_hidden_container_players_never_overlap_at_the_backpack():
    """Regression: all three players used to converge on the exact same
    backpack coordinate, rendering as one unreadable blob of overlapping
    circles and labels once everyone had arrived."""
    s = scenario_hidden_container()
    n = int(s.duration_s * 20) + 1
    for i in range(n):
        t = i / 20.0
        snap = s.snapshot_at(t)
        positions = {pid: p.pos for pid, p in snap.players.items()}
        for a, b in itertools.combinations(positions, 2):
            dist = math.hypot(
                positions[a][0] - positions[b][0], positions[a][1] - positions[b][1]
            )
            assert dist > PLAYER_RADIUS, f"t={t}: {a} and {b} overlap (dist={dist:.1f})"
