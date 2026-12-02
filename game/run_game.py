"""The game: play a scenario, pause at a random moment, collect guesses
from the audience, the belief model alone, the LLM alone, and the hybrid
(belief + LLM), reveal ground truth, and keep score.

Controls:
  during playback   space=pause  esc=quit
  at the question    1/2/3=guess that player, u=guess unknown
  at the reveal       space=next round
"""

from __future__ import annotations

import random
import sys

import pygame

from sim.config import FPS, ROOM_H, ROOM_W
from sim.renderer import (
    draw_ball,
    draw_belief_panel,
    draw_camera_cone,
    draw_containers,
    draw_detection_rings,
    draw_occluders,
    draw_players,
    draw_room,
)

from belief.model import UNKNOWN, BeliefModel

from narrator.narrator import Narrator

from game.config import GameConfig
from game.renderer import (
    draw_claims_panel,
    draw_custody_timeline,
    draw_footer_disclaimer,
    draw_question_prompt,
    draw_reveal_banner,
    draw_scoreboard,
    draw_thinking_banner,
)
from game.round import compute_guesses, prepare_round
from game.scoreboard import Scoreboard
from game.timeline import build_custody_segments

GUESS_KEYS = {
    pygame.K_1: "P1",
    pygame.K_2: "P2",
    pygame.K_3: "P3",
    pygame.K_u: UNKNOWN,
}

PLAYING, QUESTION, THINKING, REVEAL = "playing", "question", "thinking", "reveal"


class GameSession:
    def __init__(self, rng: random.Random, narrator: Narrator, scoreboard: Scoreboard):
        self.rng = rng
        self.narrator = narrator
        self.scoreboard = scoreboard
        self.state = PLAYING
        self.start_new_round()

    def start_new_round(self) -> None:
        # prepare_round already computed the full, deterministic event log
        # up to pause_t. The live view replays that exact same log paced
        # out over real time, instead of running a second independent
        # DetectionStream -- that way the belief state the audience watches
        # evolve is guaranteed to end up identical to the one used for
        # scoring, with no risk of the two diverging from tick-timing jitter.
        self.setup = prepare_round(config=GameConfig(), rng=self.rng)
        self.belief = BeliefModel()
        self.event_idx = 0
        self.t = 0.0
        self.player_detected = {pid: False for pid in self.setup.scenario.player_paths}
        self.ball_detected = False
        self.audience_guess: str | None = None
        self.automated_guesses: dict | None = None
        self.state = PLAYING

    def step(self, dt: float) -> None:
        if self.state != PLAYING:
            return
        self.t = min(self.t + dt, self.setup.pause_t)

        event_log = self.setup.event_log
        while self.event_idx < len(event_log) and event_log[self.event_idx]["t"] <= self.t:
            event = event_log[self.event_idx]
            self.belief.observe(event)
            if event["type"] == "person_pos":
                self.player_detected[event["id"]] = True
            elif event["type"] == "person_left_view":
                self.player_detected[event["id"]] = False
            elif event["type"] == "ball_seen":
                self.ball_detected = True
            elif event["type"] == "ball_lost":
                self.ball_detected = False
            self.event_idx += 1
        self.belief.step(self.t)

        if self.t >= self.setup.pause_t:
            self.state = QUESTION

    def record_audience_guess(self, guess: str) -> None:
        self.audience_guess = guess
        self.state = THINKING

    def resolve_guesses(self) -> None:
        self.automated_guesses = compute_guesses(self.setup, self.narrator)
        all_guesses = {"audience": self.audience_guess, **{
            k: v["guess"] for k, v in self.automated_guesses.items()
        }}
        for guesser, guess in all_guesses.items():
            self.scoreboard.record(guesser, guess == self.setup.ground_truth_holder)
        self.state = REVEAL


def _claims_display(session: GameSession) -> tuple[dict, dict]:
    guess_text: dict[str, str] = {"audience": session.audience_guess or "?"}
    correctness: dict[str, bool | None] = {}
    if session.state == THINKING:
        guess_text.update(
            {"belief_alone": "...", "llm_alone": "thinking...", "hybrid": "thinking..."}
        )
        correctness = {k: None for k in ["audience", "belief_alone", "llm_alone", "hybrid"]}
    elif session.state == REVEAL and session.automated_guesses:
        gt = session.setup.ground_truth_holder
        for k, v in session.automated_guesses.items():
            guess_text[k] = v["guess"]
        correctness["audience"] = session.audience_guess == gt
        for k, v in session.automated_guesses.items():
            correctness[k] = v["guess"] == gt
    else:
        guess_text.update({"belief_alone": "?", "llm_alone": "?", "hybrid": "?"})
        correctness = {k: None for k in ["audience", "belief_alone", "llm_alone", "hybrid"]}
    return guess_text, correctness


def main() -> int:
    pygame.init()
    screen = pygame.display.set_mode((ROOM_W, ROOM_H))
    pygame.display.set_caption("worldstate: the game (M5)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("menlo,consolas,monospace", 16)

    rng = random.Random()
    narrator = Narrator()
    scoreboard = Scoreboard()
    session = GameSession(rng, narrator, scoreboard)

    running = True
    paused = False
    while running:
        dt = clock.tick(FPS) / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif session.state == PLAYING and event.key == pygame.K_SPACE:
                    paused = not paused
                elif session.state == QUESTION and event.key in GUESS_KEYS:
                    session.record_audience_guess(GUESS_KEYS[event.key])
                elif session.state == REVEAL and event.key == pygame.K_SPACE:
                    session.start_new_round()
                    paused = False

        if session.state == PLAYING and not paused:
            session.step(dt)

        snap = session.setup.scenario.snapshot_at(session.t)

        draw_room(screen)
        draw_occluders(screen)
        draw_containers(screen, font)
        draw_camera_cone(screen)
        draw_players(screen, snap, font)
        draw_ball(screen, snap)
        draw_detection_rings(screen, snap, session.player_detected, session.ball_detected)

        belief_query = (
            session.setup.belief_query if session.state != PLAYING else session.belief.query()
        )
        draw_belief_panel(
            screen,
            font,
            belief_query.distribution,
            belief_query.top_holder,
            belief_query.top_prob,
            belief_query.entropy,
        )

        segments = build_custody_segments(session.setup.event_log, session.t)
        draw_custody_timeline(screen, font, segments, session.setup.pause_t)
        draw_footer_disclaimer(screen, font)

        # The claims/scoreboard panels sit where a player can be standing
        # (bottom corners), so only bring them in once the round has
        # actually paused for a question -- during live playback they'd
        # just permanently cover a player for no reason.
        if session.state != PLAYING:
            guess_text, correctness = _claims_display(session)
            draw_claims_panel(screen, font, guess_text, correctness)
            draw_scoreboard(screen, font, scoreboard.summary())

        if session.state == QUESTION:
            draw_question_prompt(screen, font)
        elif session.state == THINKING:
            draw_thinking_banner(screen, font)
            pygame.display.flip()
            session.resolve_guesses()
            continue
        elif session.state == REVEAL:
            draw_reveal_banner(screen, font, session.setup.ground_truth_holder)

        pygame.display.flip()

    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
