"""A simulated robot agent: an egocentric camera that moves around the
room and posts its own claims about what it currently sees. This is the
'position, egocentric observation, claim output' interface the brief asks
for, so a real driver (Isaac Sim, a physical robot) can later replace
RobotAgent.observe without anything downstream (verification, scoring)
needing to change.
"""

from __future__ import annotations

from dataclasses import dataclass

from sim.entities import Camera, WorldSnapshot

from perception.camera import VirtualCamera, default_occluders

from robots.config import ROBOT_FOV_DEG, ROBOT_RANGE


@dataclass(frozen=True)
class RobotClaim:
    t: float
    robot_id: str
    pos: tuple[float, float]
    facing_deg: float
    sees_ball: bool
    claimed_holder: str | None
    claimed_pos: tuple[float, float] | None


class RobotAgent:
    def __init__(self, robot_id: str):
        self.robot_id = robot_id
        self.occluders = default_occluders()

    def observe(
        self, t: float, pos: tuple[float, float], facing_deg: float, snap: WorldSnapshot
    ) -> RobotClaim:
        camera = Camera(pos=pos, facing_deg=facing_deg, fov_deg=ROBOT_FOV_DEG, range=ROBOT_RANGE)
        vcam = VirtualCamera(camera, occluders=self.occluders)
        visible_players = vcam.visible_players(snap)
        sees_ball = vcam.ball_visible(snap, visible_players)

        if not sees_ball:
            return RobotClaim(
                t=t,
                robot_id=self.robot_id,
                pos=pos,
                facing_deg=facing_deg,
                sees_ball=False,
                claimed_holder=None,
                claimed_pos=None,
            )
        return RobotClaim(
            t=t,
            robot_id=self.robot_id,
            pos=pos,
            facing_deg=facing_deg,
            sees_ball=True,
            claimed_holder=snap.ball.holder,
            claimed_pos=snap.ball.pos,
        )
