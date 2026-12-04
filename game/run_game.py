"""The game: play a scenario, pause for a question, collect guesses from
the audience, video analytics alone, and the embodied AI hybrid
(video analytics + LLM), reveal ground truth, and keep score. The LLM
given only the raw detection log (no video analytics) was dropped as a
compared guesser -- see STATUS.md.

Controls:
  during playback   space=pause  return=ask now  f=cycle playback speed
                     1-4=jump to that scenario now  esc=quit
  at the question    1/2/3=guess that player, u=guess unknown
  at the reveal      space=next round (same scenario-selection keys work
                      here too, to pick what the next round plays)

A round auto-pauses at a random moment on its own, but you don't have to
wait for it: press return any time during playback to ask "who has the
ball?" right now instead -- handy for catching a fake pass or a handoff
right as it happens rather than waiting for a random moment.

All data panels (legend, belief bars, timeline, claims, scoreboard) live
in a sidebar to the right of the room, so they never cover a player.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import pygame

from sim.config import FPS, ROOM_W
from sim.entities import BallState
from sim.renderer import (
    draw_ball,
    draw_belief_panel,
    draw_camera_cone,
    draw_containers,
    draw_detection_rings,
    draw_floor_grid,
    draw_legend,
    draw_occluders,
    draw_players,
    draw_room,
)
from sim.scenarios import SCENARIOS

from perception.config import PerceptionConfig
from perception.stream import DetectionStream

from belief.model import UNKNOWN, BeliefModel

from narrator.narrator import Narrator

from game.config import GameConfig
from game.renderer import (
    BELIEF_Y,
    GAME_WINDOW_H,
    GAME_WINDOW_W,
    LEGEND_Y,
    SIDEBAR_X,
    draw_claims_panel,
    draw_custody_timeline,
    draw_question_prompt,
    draw_reveal_banner,
    draw_scoreboard,
    draw_thinking_banner,
)
from game.round import (
    BACKPACK,
    PLAYABLE_SCENARIO_KEYS,
    ground_truth_label,
    guess_all,
    guess_is_correct,
    pick_target_pause_t,
)
from game.scoreboard import Scoreboard
from game.timeline import build_custody_segments_with_assumptions

GUESS_KEYS = {
    pygame.K_1: "P1",
    pygame.K_2: "P2",
    pygame.K_3: "P3",
    pygame.K_u: UNKNOWN,
    pygame.K_b: BACKPACK,
}
# Game-facing keys 1-4 map to the 4 playable scenarios in order (not
# necessarily scenario "1".."4" -- see PLAYABLE_SCENARIO_KEYS). The on-screen
# hint always shows the scenario's name too, so this never needs memorizing.
SCENARIO_KEYS = {
    pygame.K_1: PLAYABLE_SCENARIO_KEYS[0],
    pygame.K_2: PLAYABLE_SCENARIO_KEYS[1],
    pygame.K_3: PLAYABLE_SCENARIO_KEYS[2],
    pygame.K_4: PLAYABLE_SCENARIO_KEYS[3],
}
SPEED_LEVELS = [1.0, 2.0, 4.0, 8.0, 16.0]

PLAYING, QUESTION, THINKING, REVEAL = "playing", "question", "thinking", "reveal"

_AUDIO_DIR = Path(__file__).resolve().parent.parent / "assets" / "audio"
BACKGROUND_MUSIC_PATHS = {
    "calm": _AUDIO_DIR / "background_loop_calm.wav",
    "medium": _AUDIO_DIR / "background_loop_medium.wav",
    "fast": _AUDIO_DIR / "background_loop_fast.wav",
}


def music_tier_for_speed(speed_idx: int) -> str:
    """Faster playback speed = faster-paced music -- the tempo tracks the
    same 'f' key that speeds up the ball, so the music speeding up reads
    as a direct response to the action rather than an unrelated loop."""
    if speed_idx <= 1:  # 1x, 2x
        return "calm"
    if speed_idx == 2:  # 4x
        return "medium"
    return "fast"  # 8x, 16x


def init_background_music() -> bool:
    """Loads the procedurally generated ambient loop (see
    assets/audio/generate_background_loop.py -- no external samples, so
    no copyright/licensing concerns). Returns False instead of raising if
    there's no audio device available (e.g. a headless/CI environment),
    so the game is fully playable without sound either way."""
    try:
        pygame.mixer.init()
        pygame.mixer.music.load(str(BACKGROUND_MUSIC_PATHS["calm"]))
        pygame.mixer.music.set_volume(0.35)
        return True
    except pygame.error:
        return False


class GameSession:
    def __init__(self, rng: random.Random, narrator: Narrator, scoreboard: Scoreboard):
        self.rng = rng
        self.narrator = narrator
        self.scoreboard = scoreboard
        self.config = GameConfig()
        self.start_new_round()

    def start_new_round(self, scenario_key: str | None = None) -> None:
        key = scenario_key or self.rng.choice(PLAYABLE_SCENARIO_KEYS)
        self.scenario = SCENARIOS[key]
        self.target_pause_t = pick_target_pause_t(self.scenario, self.config, self.rng)

        perception_config = PerceptionConfig()
        self.det_stream = DetectionStream(seed=self.scenario.seed, config=perception_config)
        self._perception_interval = perception_config.tick_interval_s
        self.belief = BeliefModel()
        self.event_log: list[dict] = []
        self.belief_history: list[tuple[float, str, float]] = []
        self._perception_acc = 0.0

        self.t = 0.0
        self.player_detected = {pid: False for pid in self.scenario.player_paths}
        self.ball_detected = False
        self.audience_guess: str | None = None
        self.automated_guesses: dict | None = None
        self.actual_pause_t: float | None = None
        self.ground_truth_holder: str | None = None
        self.pending_question = False
        self.state = PLAYING

    def request_question_now(self) -> None:
        """Ask "who has the ball?" right now instead of waiting for the
        random auto-pause. Still waits out a mid-flight moment so the
        reveal is always a clean single holder."""
        if self.state == PLAYING:
            self.pending_question = True

    def step(self, dt: float) -> None:
        if self.state != PLAYING:
            return
        self.t = min(self.t + dt, self.scenario.duration_s)

        self._perception_acc += dt
        if self._perception_acc >= self._perception_interval:
            self._perception_acc = 0.0
            snap = self.scenario.snapshot_at(self.t)
            for event in self.det_stream.tick(self.t, snap):
                self.event_log.append(event)
                self.belief.observe(event)
                if event["type"] == "person_pos":
                    self.player_detected[event["id"]] = True
                elif event["type"] == "person_left_view":
                    self.player_detected[event["id"]] = False
                elif event["type"] == "ball_seen":
                    self.ball_detected = True
                elif event["type"] == "ball_lost":
                    self.ball_detected = False
        else:
            self.belief.step(self.t)

        query = self.belief.query()
        self.belief_history.append((self.t, query.top_holder, query.top_prob))

        should_pause = self.pending_question or self.t >= self.target_pause_t
        ball_now = self.scenario.ball_at(self.t)
        if should_pause and ball_now.state != BallState.IN_FLIGHT:
            self.actual_pause_t = self.t
            self.ground_truth_holder = ground_truth_label(ball_now)
            self.state = QUESTION
        elif self.t >= self.scenario.duration_s:
            # scenario ran out before any pause condition landed outside a
            # flight window (shouldn't normally happen); pause here anyway
            self.actual_pause_t = self.t
            self.ground_truth_holder = ground_truth_label(ball_now)
            self.state = QUESTION

    def record_audience_guess(self, guess: str) -> None:
        self.audience_guess = guess
        self.state = THINKING

    def resolve_guesses(self) -> None:
        self.automated_guesses = guess_all(self.belief.query(), self.narrator)
        all_guesses = {"audience": self.audience_guess, **{
            k: v["guess"] for k, v in self.automated_guesses.items()
        }}
        for guesser, guess in all_guesses.items():
            self.scoreboard.record(guesser, guess_is_correct(guess, self.ground_truth_holder))
        self.state = REVEAL


def should_show_ball(state: str, ball_detected: bool) -> bool:
    """While playing, fog of war: only show the ball when the camera
    currently detects it. Once a question is posed (QUESTION/THINKING),
    hide it unconditionally -- even if it happened to be detected the
    instant play paused -- otherwise most rounds of an "all visible"
    scenario like simple_passes would land on a trivially visible ball
    and never actually require a guess. REVEAL is the one moment ground
    truth is shown on purpose."""
    if state == REVEAL:
        return True
    return state == PLAYING and ball_detected


def _claims_display(session: GameSession) -> tuple[dict, dict]:
    guess_text: dict[str, str] = {"audience": session.audience_guess or "?"}
    correctness: dict[str, bool | None] = {}
    if session.state == THINKING:
        guess_text.update({"belief_alone": "...", "hybrid": "thinking..."})
        correctness = {k: None for k in ["audience", "belief_alone", "hybrid"]}
    elif session.state == REVEAL and session.automated_guesses:
        gt = session.ground_truth_holder
        for k, v in session.automated_guesses.items():
            guess_text[k] = v["guess"]
        correctness["audience"] = guess_is_correct(session.audience_guess, gt)
        for k, v in session.automated_guesses.items():
            correctness[k] = guess_is_correct(v["guess"], gt)
    else:
        guess_text.update({"belief_alone": "?", "hybrid": "?"})
        correctness = {k: None for k in ["audience", "belief_alone", "hybrid"]}
    return guess_text, correctness


def main() -> int:
    pygame.init()
    screen = pygame.display.set_mode((GAME_WINDOW_W, GAME_WINDOW_H))
    pygame.display.set_caption("worldstate: the game (M5)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("menlo,consolas,monospace", 16)
    big_font = pygame.font.SysFont("menlo,consolas,monospace", 26, bold=True)

    rng = random.Random()
    narrator = Narrator()
    scoreboard = Scoreboard()
    session = GameSession(rng, narrator, scoreboard)

    audio_ready = init_background_music()
    music_started = False
    music_paused = True
    current_music_tier = "calm"

    running = True
    paused = False
    speed_idx = 0

    while running:
        dt = clock.tick(FPS) / 1000.0

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE and session.state == PLAYING:
                    paused = not paused
                elif event.key == pygame.K_RETURN and session.state == PLAYING:
                    session.request_question_now()
                elif event.key == pygame.K_f and session.state == PLAYING:
                    speed_idx = (speed_idx + 1) % len(SPEED_LEVELS)
                elif event.key in SCENARIO_KEYS and session.state in (PLAYING, REVEAL):
                    session.start_new_round(scenario_key=SCENARIO_KEYS[event.key])
                    paused = False
                    speed_idx = 0
                elif session.state == QUESTION and event.key in GUESS_KEYS:
                    session.record_audience_guess(GUESS_KEYS[event.key])
                elif session.state == REVEAL and event.key == pygame.K_SPACE:
                    session.start_new_round()
                    paused = False
                    speed_idx = 0

        if session.state == PLAYING and not paused:
            session.step(dt * SPEED_LEVELS[speed_idx])

        # Background music only plays while the ball/players are actually
        # moving: silent during the question/thinking/reveal states and
        # while the presenter has paused playback by hand. Its tempo
        # tracks the current playback speed (same 'f' key), so speeding
        # up the ball speeds up the music too.
        if audio_ready:
            should_play_music = session.state == PLAYING and not paused
            desired_tier = music_tier_for_speed(speed_idx)
            tier_changed = desired_tier != current_music_tier
            if should_play_music and (not music_started or music_paused or tier_changed):
                if tier_changed or not music_started:
                    pygame.mixer.music.load(str(BACKGROUND_MUSIC_PATHS[desired_tier]))
                    pygame.mixer.music.set_volume(0.35)
                    current_music_tier = desired_tier
                    pygame.mixer.music.play(loops=-1)
                    music_started = True
                else:
                    pygame.mixer.music.unpause()
                music_paused = False
            elif not should_play_music and music_started and not music_paused:
                pygame.mixer.music.pause()
                music_paused = True

        snap = session.scenario.snapshot_at(session.t)

        draw_room(screen)
        draw_floor_grid(screen)
        draw_occluders(screen, font)
        draw_containers(screen, font)
        draw_camera_cone(screen)
        draw_players(screen, snap, font)
        if should_show_ball(session.state, session.ball_detected):
            draw_ball(screen, snap)
        # The ball's ring would otherwise leak its position even once the
        # ball itself is hidden (a ring with nothing inside it still marks
        # the spot), so it follows the same rule -- except at REVEAL, where
        # a "detected" ring no longer means anything (we're showing ground
        # truth, not perception), so it's left off entirely there too.
        ball_ring_detected = session.ball_detected and session.state == PLAYING
        draw_detection_rings(
            screen, snap, session.player_detected, ball_ring_detected, hide_undetected_ball=True
        )

        # sidebar: always-visible panels first
        draw_legend(screen, font, SIDEBAR_X, LEGEND_Y)
        belief_query = session.belief.query()
        draw_belief_panel(
            screen,
            font,
            belief_query.distribution,
            belief_query.top_holder,
            belief_query.top_prob,
            belief_query.entropy,
            x0=SIDEBAR_X,
            y0=BELIEF_Y,
            reveal=session.state in (THINKING, REVEAL),
        )
        segments = build_custody_segments_with_assumptions(
            session.event_log, session.belief_history, session.t
        )
        draw_custody_timeline(screen, font, segments, session.scenario.duration_s)
        draw_scoreboard(screen, font, scoreboard.summary())

        # claims panel only once there's something to claim
        if session.state != PLAYING:
            guess_text, correctness = _claims_display(session)
            draw_claims_panel(screen, font, guess_text, correctness)

        if session.state == PLAYING:
            hint = font.render(
                f"[{session.scenario.key}] {session.scenario.name}  speed={SPEED_LEVELS[speed_idx]:.0f}x"
                f"{'  [PAUSED]' if paused else ''}   return=ask now   1-4=jump to scenario",
                True,
                (200, 200, 200),
            )
            screen.blit(hint, (10, 10))
        elif session.state == QUESTION:
            draw_question_prompt(screen, font)
        elif session.state == THINKING:
            draw_thinking_banner(screen, font)
            pygame.display.flip()
            session.resolve_guesses()
            continue
        elif session.state == REVEAL:
            hybrid_explanation = (
                session.automated_guesses["hybrid"]["detail"] if session.automated_guesses else None
            )
            draw_reveal_banner(screen, font, big_font, session.ground_truth_holder, hybrid_explanation)

        pygame.display.flip()

    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
