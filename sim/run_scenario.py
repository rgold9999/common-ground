"""Interactive viewer for sim scenarios (M1: sim and ground truth).

Controls:
  space  pause / resume
  r      restart current scenario
  1-3    choose scenario (simple_passes, walk_behind, fake_pass)
  g      toggle ground-truth overlay (development only)
  esc    quit

While a scenario plays, ground truth is logged to data/runs/*.jsonl.
"""

from __future__ import annotations

import sys

import pygame

from sim.config import FPS, ROOM_H, ROOM_W, SNAPSHOT_INTERVAL_S
from sim.ground_truth import GroundTruthLogger, events_due
from sim.renderer import draw_ball, draw_camera_cone, draw_hud, draw_occluders, draw_players, draw_room
from sim.scenarios import get_scenario
from sim.world import World


def _new_world_and_logger(key: str) -> tuple[World, GroundTruthLogger]:
    scenario = get_scenario(key)
    world = World(scenario)
    logger = GroundTruthLogger(scenario)
    return world, logger


def main() -> int:
    pygame.init()
    screen = pygame.display.set_mode((ROOM_W, ROOM_H))
    pygame.display.set_caption("worldstate: sim (M1)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("menlo,consolas,monospace", 16)

    world, logger = _new_world_and_logger("1")
    overlay_on = True
    snapshot_acc = 0.0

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
                    logger.close(final_t=world.t)
                    world, logger = _new_world_and_logger(world.scenario.key)
                    snapshot_acc = 0.0
                elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                    key = {pygame.K_1: "1", pygame.K_2: "2", pygame.K_3: "3"}[event.key]
                    logger.close(final_t=world.t)
                    world, logger = _new_world_and_logger(key)
                    snapshot_acc = 0.0
                elif event.key == pygame.K_g:
                    overlay_on = not overlay_on

        prev_t = world.t
        world.step(dt)

        if not world.paused:
            for due_t, etype, fields in events_due(world.scenario, prev_t, world.t):
                logger.log_event(due_t, etype, **fields)
            snapshot_acc += dt
            if snapshot_acc >= SNAPSHOT_INTERVAL_S:
                logger.log_snapshot(world.snapshot())
                snapshot_acc = 0.0

        snap = world.snapshot()

        draw_room(screen)
        draw_occluders(screen)
        draw_camera_cone(screen)
        draw_players(screen, snap, font)
        draw_ball(screen, snap)

        gt_lines = [
            f"ball: holder={snap.ball.holder}  state={snap.ball.state.value}  "
            f"pos=({snap.ball.pos[0]:.0f},{snap.ball.pos[1]:.0f})",
            f"log: {logger.path.name}",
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

    logger.close(final_t=world.t)
    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
