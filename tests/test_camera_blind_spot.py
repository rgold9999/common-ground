"""The camera_blind_spot scenario (key "7") and its draw_camera_shadow
visualization exist purely to illustrate where the one fixed camera is
and what it structurally cannot see -- never part of the playable
audience game. These tests guard the isolation itself (every other
scenario is untouched, the game's rotation never picks "7") as much as
the feature.
"""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

pygame.init()
pygame.font.init()

from sim.config import CAMERA_POS, OCCLUDERS
from sim.entities import Occluder
from sim.renderer import draw_camera_shadow, draw_room
from sim.scenarios import SCENARIOS, scenario_camera_blind_spot

from perception.geometry import line_of_sight_clear

from game.round import PLAYABLE_SCENARIO_KEYS

FONT = pygame.font.SysFont("menlo,consolas,monospace", 16)


def test_camera_blind_spot_is_registered_and_opts_in():
    s = SCENARIOS["7"]
    assert s.name == "camera_blind_spot"
    assert s.show_camera_shadow is True


def test_every_other_scenario_leaves_the_shadow_off():
    for key, s in SCENARIOS.items():
        if key == "7":
            continue
        assert s.show_camera_shadow is False, f"scenario {key} unexpectedly opted in"


def test_camera_blind_spot_is_not_in_the_playable_rotation():
    assert "7" not in PLAYABLE_SCENARIO_KEYS


def test_p1_actually_pauses_inside_the_real_blind_spot():
    # cross-checked against line_of_sight_clear (the real oracle
    # perception uses), not just the scenario's own claimed coordinates
    s = scenario_camera_blind_spot()
    occ = [Occluder(name=o["name"], rect=o["rect"]) for o in OCCLUDERS]
    pause_pos = s.player_pos("P1", 8.0)  # mid-pause, t in [5, 11]
    assert line_of_sight_clear(CAMERA_POS, pause_pos, occ, []) is False

    start_pos = s.player_pos("P1", 0.0)
    assert line_of_sight_clear(CAMERA_POS, start_pos, occ, []) is True


def test_draw_camera_shadow_smoke():
    screen = pygame.Surface((1000, 700))
    draw_room(screen)
    draw_camera_shadow(screen, FONT)  # must not raise
