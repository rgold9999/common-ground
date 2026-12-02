import itertools
import math

from sim.config import PLAYER_RADIUS
from sim.scenarios import SCENARIOS

from perception.camera import VirtualCamera
from perception.stream import make_camera


SCENARIOS_WITH_SWAPS = ["1", "2", "4", "6"]


def test_no_player_collisions_during_swaps():
    """Two players swapping places must never occupy (near enough to) the
    same point -- regression for a bug where both walked the same direct
    line in opposite directions and collided exactly at the midpoint.

    Scoped to the scenarios with the swap mechanic: hidden_container (5)
    has its own, intentional close approach (P2 walks up to the backpack
    to retrieve the ball from where P1 is standing), which is a documented,
    deliberate overlap, not a swap-related bug.
    """
    for key in SCENARIOS_WITH_SWAPS:
        scenario = SCENARIOS[key]
        n = int(scenario.duration_s * 10) + 1
        for i in range(n):
            t = i / 10.0
            snap = scenario.snapshot_at(t)
            positions = {pid: p.pos for pid, p in snap.players.items()}
            for a, b in itertools.combinations(positions, 2):
                dist = math.hypot(
                    positions[a][0] - positions[b][0], positions[a][1] - positions[b][1]
                )
                assert dist > PLAYER_RADIUS, (
                    f"{scenario.name} t={t}: {a} and {b} overlap (dist={dist:.1f})"
                )


def test_exit_reenter_bystanders_visible_while_stationary():
    """Regression: P2 and P3 used to share an x-coordinate, putting one
    directly behind the other on the same camera ray."""
    cam = VirtualCamera(make_camera())
    s = SCENARIOS["6"]
    snap = s.snapshot_at(0.0)
    visible = cam.visible_players(snap)
    assert visible["P2"] is True
    assert visible["P3"] is True
