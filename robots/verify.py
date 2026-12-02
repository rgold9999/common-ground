"""The ceiling camera verifies each robot claim. Verification compares a
robot's claim against the ceiling camera's own geometric view (FOV +
line-of-sight from sim ground truth), not ground truth itself and not the
ceiling camera's noisy detection stream -- the ceiling camera is the
reference other sensors are checked against here, so it is queried clean
(deterministically) rather than through its own drop/jitter model, which
is a separate concern (perception/noise.py) that only matters for what
the belief model sees.
"""

from __future__ import annotations

from sim.entities import WorldSnapshot

from perception.camera import VirtualCamera

from robots.agent import RobotClaim


def verify_claim(claim: RobotClaim, snap: WorldSnapshot, ceiling_camera: VirtualCamera) -> dict:
    ceiling_visible_players = ceiling_camera.visible_players(snap)
    ceiling_sees_ball = ceiling_camera.ball_visible(snap, ceiling_visible_players)
    ceiling_holder = snap.ball.holder if ceiling_sees_ball else None

    if claim.sees_ball != ceiling_sees_ball:
        agrees, reason = False, "visibility_mismatch"
    elif claim.sees_ball and claim.claimed_holder != ceiling_holder:
        agrees, reason = False, "holder_mismatch"
    else:
        agrees, reason = True, None

    return {
        "t": claim.t,
        "robot_id": claim.robot_id,
        "agrees": agrees,
        "reason": reason,
        "robot_sees_ball": claim.sees_ball,
        "robot_claimed_holder": claim.claimed_holder,
        "ceiling_sees_ball": ceiling_sees_ball,
        "ceiling_holder": ceiling_holder,
    }
