"""Interactive viewer for sim scenarios (M1 sim/ground truth + M2 perception).

Controls:
  space  pause / resume
  r      restart current scenario
  1-4,6  choose scenario (simple_passes, walk_behind, fake_pass,
         concealed_ball, exit_reenter -- "5", hidden_container/the
         backpack, was dropped: it hid the ball at the ground-truth
         level, so every camera agent lost it at the same instant no
         matter where it was pointed, which defeated the point of
         having several independently-occluded agents)
  7      camera_blind_spot -- illustrative only, not in the game's
         playable rotation: shows where the one fixed camera is and
         draws the pillar's blind spot on screen while a player pauses
         inside it
  g      toggle ground-truth overlay (development only)
  esc    quit

While a scenario plays, ground truth is logged to data/runs/*.jsonl and the
virtual camera's detection events are logged to a separate
*_detections_*.jsonl file. The ring drawn around each player/the ball shows
what the camera currently reports as detected (green) vs not (red); this is
perception's view and can disagree with the filled, ground-truth circle
underneath it, especially during occlusion or a dropped detection.
"""

from __future__ import annotations

import sys

import pygame

from sim.config import FPS, ROOM_H, ROOM_W, SNAPSHOT_INTERVAL_S
from sim.ground_truth import GroundTruthLogger, events_due
from sim.renderer import (
    draw_ball,
    draw_belief_panel,
    draw_camera_cone,
    draw_camera_shadow,
    draw_detection_rings,
    draw_hud,
    draw_occluders,
    draw_players,
    draw_room,
)
from sim.scenarios import get_scenario
from sim.world import World

from perception.config import PerceptionConfig
from perception.stream import DetectionLogger, DetectionStream

from belief.model import BeliefModel

PERCEPTION_CONFIG = PerceptionConfig()


def _new_session(key: str):
    scenario = get_scenario(key)
    world = World(scenario)
    gt_logger = GroundTruthLogger(scenario)
    det_stream = DetectionStream(seed=scenario.seed, config=PERCEPTION_CONFIG)
    det_logger = DetectionLogger(scenario, PERCEPTION_CONFIG)
    belief = BeliefModel()
    return world, gt_logger, det_stream, det_logger, belief


def main() -> int:
    pygame.init()
    screen = pygame.display.set_mode((ROOM_W, ROOM_H))
    pygame.display.set_caption("Common Ground: sim + perception (M1/M2)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("menlo,consolas,monospace", 16)

    world, gt_logger, det_stream, det_logger, belief = _new_session("1")
    overlay_on = True
    gt_snapshot_acc = 0.0
    perception_acc = 0.0
    player_detected: dict[str, bool] = {pid: False for pid in world.scenario.player_paths}
    ball_detected = False

    def close_loggers(final_t: float) -> None:
        gt_logger.close(final_t=final_t)
        det_logger.close(final_t=final_t)

    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    world.toggle_pause()
                elif event.key == pygame.K_r:
                    close_loggers(world.t)
                    world, gt_logger, det_stream, det_logger, belief = _new_session(
                        world.scenario.key
                    )
                    gt_snapshot_acc = perception_acc = 0.0
                    player_detected = {pid: False for pid in world.scenario.player_paths}
                    ball_detected = False
                elif event.key in (
                    pygame.K_1,
                    pygame.K_2,
                    pygame.K_3,
                    pygame.K_4,
                    pygame.K_6,
                    pygame.K_7,
                ):
                    key = {
                        pygame.K_1: "1",
                        pygame.K_2: "2",
                        pygame.K_3: "3",
                        pygame.K_4: "4",
                        pygame.K_6: "6",
                        pygame.K_7: "7",
                    }[event.key]
                    close_loggers(world.t)
                    world, gt_logger, det_stream, det_logger, belief = _new_session(key)
                    gt_snapshot_acc = perception_acc = 0.0
                    player_detected = {pid: False for pid in world.scenario.player_paths}
                    ball_detected = False
                elif event.key == pygame.K_g:
                    overlay_on = not overlay_on

        prev_t = world.t
        world.step(dt)

        if not world.paused:
            for due_t, etype, fields in events_due(world.scenario, prev_t, world.t):
                gt_logger.log_event(due_t, etype, **fields)
            gt_snapshot_acc += dt
            if gt_snapshot_acc >= SNAPSHOT_INTERVAL_S:
                gt_logger.log_snapshot(world.snapshot())
                gt_snapshot_acc = 0.0

            perception_acc += dt
            if perception_acc >= PERCEPTION_CONFIG.tick_interval_s:
                perception_acc = 0.0
                for det_event in det_stream.tick(world.t, world.snapshot()):
                    det_logger.log(det_event)
                    belief.observe(det_event)
                    if det_event["type"] == "person_pos":
                        player_detected[det_event["id"]] = True
                    elif det_event["type"] == "person_left_view":
                        player_detected[det_event["id"]] = False
                    elif det_event["type"] == "ball_seen":
                        ball_detected = True
                    elif det_event["type"] == "ball_lost":
                        ball_detected = False
            else:
                belief.step(world.t)

        snap = world.snapshot()

        draw_room(screen)
        draw_occluders(screen, font)
        draw_camera_cone(screen)
        if world.scenario.show_camera_shadow:
            draw_camera_shadow(screen, font)
        draw_players(screen, snap, font)
        draw_ball(screen, snap)
        draw_detection_rings(screen, snap, player_detected, ball_detected)

        belief_query = belief.query()
        draw_belief_panel(
            screen,
            font,
            belief_query.distribution,
            belief_query.top_holder,
            belief_query.top_prob,
            belief_query.entropy,
        )

        gt_lines = [
            f"ball: holder={snap.ball.holder}  state={snap.ball.state.value}  "
            f"pos=({snap.ball.pos[0]:.0f},{snap.ball.pos[1]:.0f})",
            f"ground truth log: {gt_logger.path.name}",
            f"detection log: {det_logger.path.name}",
        ]
        draw_hud(
            screen,
            font,
            world.scenario.name,
            world.t,
            world.scenario.duration_s,
            world.paused,
            overlay_on,
            gt_lines,
        )

        pygame.display.flip()

    close_loggers(world.t)
    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
