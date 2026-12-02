"""VirtualCamera: ground-truth visibility (no noise) for players and the ball.

Visibility = inside the FOV cone AND line of sight not blocked by an
occluder or another player's body AND not concealed.
"""

from __future__ import annotations

from sim.config import OCCLUDERS, PLAYER_RADIUS
from sim.entities import BallState, Camera, Occluder, WorldSnapshot

from perception.geometry import in_fov, line_of_sight_clear


def default_occluders() -> list[Occluder]:
    return [Occluder(name=o["name"], rect=o["rect"]) for o in OCCLUDERS]


class VirtualCamera:
    def __init__(self, camera: Camera, occluders: list[Occluder] | None = None):
        self.camera = camera
        self.occluders = default_occluders() if occluders is None else occluders

    def visible_players(self, snap: WorldSnapshot) -> dict[str, bool]:
        result: dict[str, bool] = {}
        for pid, player in snap.players.items():
            if not in_fov(self.camera, player.pos):
                result[pid] = False
                continue
            blockers = [
                (other.pos, PLAYER_RADIUS) for oid, other in snap.players.items() if oid != pid
            ]
            result[pid] = line_of_sight_clear(
                self.camera.pos, player.pos, self.occluders, blockers
            )
        return result

    def ball_visible(self, snap: WorldSnapshot, visible_players: dict[str, bool]) -> bool:
        ball = snap.ball
        if ball.state in (BallState.HELD_CONCEALED, BallState.HIDDEN_CONTAINER):
            return False
        if ball.state == BallState.HELD_VISIBLE:
            return bool(ball.holder) and visible_players.get(ball.holder, False)
        if ball.state == BallState.IN_FLIGHT:
            if not in_fov(self.camera, ball.pos):
                return False
            exempt = set(ball.in_flight_pair) if ball.in_flight_pair else set()
            blockers = [
                (p.pos, PLAYER_RADIUS) for pid, p in snap.players.items() if pid not in exempt
            ]
            return line_of_sight_clear(self.camera.pos, ball.pos, self.occluders, blockers)
        return False
