"""The game: play a scenario, pause for a question, collect guesses from
the audience, video analytics alone, and the embodied AI hybrid
(video analytics + LLM), reveal ground truth, and keep score. The LLM
given only the raw detection log (no video analytics) was dropped as a
compared guesser -- see STATUS.md.

Controls:
  during playback   space=pause  return=ask now  f=cycle playback speed
                     1-3=jump to that scenario now  esc=quit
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

from sim.config import (
    AGENT_CAMERA_COLORS,
    FPS,
    MULTI_CAMERA_FOV_DEG,
    MULTI_CAMERA_RANGE,
    MULTI_CAMERAS,
    ROOM_W,
)
from sim.entities import BallState, Camera
from sim.renderer import (
    draw_ball,
    draw_belief_panel,
    draw_detection_rings,
    draw_floor_grid,
    draw_legend,
    draw_multi_camera_cones,
    draw_occluders,
    draw_players,
    draw_room,
)
from sim.scenarios import SCENARIOS

from perception.config import PerceptionConfig
from perception.stream import DetectionStream

from belief.concord import fuse_beliefs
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
    draw_multi_custody_timelines,
    draw_question_prompt,
    draw_reveal_banner,
    draw_scoreboard,
    draw_thinking_banner,
)
from game.guessers import hybrid_guess
from game.round import (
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
}
# Game-facing keys 1-3 map to the 3 playable scenarios in order (not
# necessarily scenario "1".."3" -- see PLAYABLE_SCENARIO_KEYS). The on-screen
# hint always shows the scenario's name too, so this never needs memorizing.
SCENARIO_KEYS = {
    pygame.K_1: PLAYABLE_SCENARIO_KEYS[0],
    pygame.K_2: PLAYABLE_SCENARIO_KEYS[1],
    pygame.K_3: PLAYABLE_SCENARIO_KEYS[2],
}
SPEED_LEVELS = [1.0, 2.0, 4.0, 8.0, 16.0]

PLAYING, QUESTION, THINKING, REVEAL = "playing", "question", "thinking", "reveal"


def _build_agent_cameras() -> list[Camera]:
    return [
        Camera(pos=cam["pos"], facing_deg=cam["facing_deg"], fov_deg=MULTI_CAMERA_FOV_DEG, range=MULTI_CAMERA_RANGE)
        for cam in MULTI_CAMERAS
    ]


def merge_consensus_tick(
    t: float,
    per_cam_events: list[list[dict]],
    player_ids: list[str],
    prev_ball_seen: bool,
    prev_player_seen: dict[str, bool],
    prev_last_holder: str | None,
) -> tuple[list[dict], bool, dict[str, bool], str | None]:
    """Collapse one tick's events from N independent camera agents into
    one consensus observational record -- "seen" if ANY agent currently
    reports it -- for the custody timeline and the fog-of-war rendering,
    which show one combined view of what was witnessed. This is NOT fed
    to any individual agent's belief model: each only ever observes its
    own camera's raw stream (that independence is the whole point of
    having several agents for belief/concord.py to reconcile). Pure
    function of its inputs, no hidden state, so it's testable on its own
    without a running GameSession.

    Returns (consensus_events, ball_seen_now, player_seen_now,
    last_holder) -- the last three are this tick's updated state, to
    feed back in as prev_* on the next call.
    """
    consensus: list[dict] = []
    last_holder = prev_last_holder

    ball_events = [e for cam in per_cam_events for e in cam if e["type"] == "ball_seen"]
    ball_seen_now = bool(ball_events)
    if ball_events:
        chosen = ball_events[0]
        consensus.append({**chosen, "source": "consensus"})
        if chosen.get("holder"):
            last_holder = chosen["holder"]
    elif prev_ball_seen:
        consensus.append(
            {"t": round(t, 3), "source": "consensus", "type": "ball_lost", "last_holder": last_holder}
        )

    player_seen_now: dict[str, bool] = {}
    for pid in player_ids:
        seen = [
            e for cam in per_cam_events for e in cam if e["type"] == "person_pos" and e["id"] == pid
        ]
        player_seen_now[pid] = bool(seen)
        if seen:
            consensus.append({**seen[0], "source": "consensus"})
        elif prev_player_seen.get(pid, False):
            consensus.append(
                {"t": round(t, 3), "source": "consensus", "type": "person_left_view", "id": pid}
            )

    return consensus, ball_seen_now, player_seen_now, last_holder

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
        self.cameras = _build_agent_cameras()
        # Distinct seeds per agent -- otherwise identical noise draws
        # (drop-outs, jitter, ID swaps) would line up tick for tick across
        # all three, which isn't how independent real cameras behave and
        # would make them agree more often than three genuinely separate
        # sensors actually would.
        self.det_streams = [
            DetectionStream(
                seed=self.scenario.seed * 10 + i,
                config=perception_config,
                camera=camera,
                source_id=cam["name"],
            )
            for i, (camera, cam) in enumerate(zip(self.cameras, MULTI_CAMERAS))
        ]
        self._perception_interval = perception_config.tick_interval_s
        self.beliefs = [BeliefModel() for _ in MULTI_CAMERAS]
        self.event_logs: list[list[dict]] = [[] for _ in MULTI_CAMERAS]
        self.event_log: list[dict] = []  # merged consensus log -- see merge_consensus_tick
        self.belief_history: list[tuple[float, str, float]] = []
        # One history per agent too (not just the fused one above) -- lets
        # the per-camera chain-of-custody rows show each agent's own
        # "assumed" stretches using that agent's own running guess, not
        # the fused one (which would silently borrow confidence from the
        # other two cameras for a row that's supposed to be just this one).
        self.per_agent_belief_history: list[list[tuple[float, str, float]]] = [
            [] for _ in MULTI_CAMERAS
        ]
        self._perception_acc = 0.0
        self._consensus_last_holder: str | None = None

        self.t = 0.0
        self.player_detected = {pid: False for pid in self.scenario.player_paths}
        self.ball_detected = False
        self.audience_guess: str | None = None
        self.automated_guesses: dict | None = None
        self.per_agent_queries: list | None = None
        self.per_agent_narrations: list | None = None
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
            per_cam_events: list[list[dict]] = []
            for i, stream in enumerate(self.det_streams):
                events = stream.tick(self.t, snap)
                per_cam_events.append(events)
                for event in events:
                    self.event_logs[i].append(event)
                    self.beliefs[i].observe(event)

            consensus, ball_seen_now, player_seen_now, self._consensus_last_holder = (
                merge_consensus_tick(
                    self.t,
                    per_cam_events,
                    list(self.scenario.player_paths),
                    self.ball_detected,
                    self.player_detected,
                    self._consensus_last_holder,
                )
            )
            self.event_log.extend(consensus)
            self.ball_detected = ball_seen_now
            self.player_detected = player_seen_now
        else:
            for belief in self.beliefs:
                belief.step(self.t)

        queries = [b.query() for b in self.beliefs]
        for i, q in enumerate(queries):
            self.per_agent_belief_history[i].append((self.t, q.top_holder, q.top_prob))
        fused = fuse_beliefs(queries)
        self.belief_history.append((self.t, fused.top_holder, fused.top_prob))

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
        self.per_agent_queries = [b.query() for b in self.beliefs]
        # Each camera is now a complete camera -> belief -> LLM stack in its
        # own right, not just a probability distribution: it narrates its
        # own (partial, possibly wrong) view before CONCORD ever reconciles
        # anything. Reuses hybrid_guess() unchanged -- it already works on
        # any BeliefQuery, fused or not -- so this is the same tested
        # narration path a single agent would get, just called per camera.
        # Purely illustrative: never scored, never fed back into CONCORD.
        self.per_agent_narrations = [
            hybrid_guess("Who has the ball?", q, self.narrator) for q in self.per_agent_queries
        ]
        fused_query = fuse_beliefs(self.per_agent_queries)
        self.automated_guesses = guess_all(fused_query, self.narrator)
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
        guess_text.update({"hybrid": "thinking..."})
        correctness = {k: None for k in ["audience", "hybrid"]}
    elif session.state == REVEAL and session.automated_guesses:
        gt = session.ground_truth_holder
        for k, v in session.automated_guesses.items():
            guess_text[k] = v["guess"]
        correctness["audience"] = guess_is_correct(session.audience_guess, gt)
        for k, v in session.automated_guesses.items():
            correctness[k] = guess_is_correct(v["guess"], gt)
    else:
        guess_text.update({"hybrid": "?"})
        correctness = {k: None for k in ["audience", "hybrid"]}
    return guess_text, correctness


def main() -> int:
    pygame.init()
    screen = pygame.display.set_mode((GAME_WINDOW_W, GAME_WINDOW_H))
    pygame.display.set_caption("Common Ground: the game (M5)")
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
        draw_multi_camera_cones(
            screen, session.cameras, AGENT_CAMERA_COLORS, font=font, labels=["1", "2", "3"]
        )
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
        agent_queries = [b.query() for b in session.beliefs]
        fused_query = fuse_beliefs(agent_queries)
        agent_summaries = [
            (cam["name"], q.top_holder, q.top_prob, color)
            for cam, q, color in zip(MULTI_CAMERAS, agent_queries, AGENT_CAMERA_COLORS)
        ]
        draw_belief_panel(
            screen,
            font,
            fused_query.distribution,
            fused_query.top_holder,
            fused_query.top_prob,
            fused_query.entropy,
            x0=SIDEBAR_X,
            y0=BELIEF_Y,
            reveal=session.state in (THINKING, REVEAL),
            agent_summaries=agent_summaries,
        )
        cam_labels = [cam["name"] for cam in MULTI_CAMERAS]
        per_cam_segments = [
            build_custody_segments_with_assumptions(
                session.event_logs[i], session.per_agent_belief_history[i], session.t
            )
            for i in range(len(MULTI_CAMERAS))
        ]
        # Scaled to the round's own pause point, not the scenario's full
        # duration -- a round almost always pauses well before the
        # scenario would otherwise end (pause_max_frac=0.85, or earlier
        # still on a manual "ask now"), so scaling to duration_s left a
        # misleadingly long gray "unreached" tail on every bar, every
        # round, that read as "unknown" rather than "nothing happened
        # here yet because play stopped first". actual_pause_t (set once
        # the round leaves PLAYING) is the real achieved endpoint;
        # target_pause_t (set at round start, never moves) is the planned
        # one, used only until the round actually pauses, so the bar
        # doesn't jitter every tick while playing.
        custody_duration = (
            session.actual_pause_t if session.actual_pause_t is not None else session.target_pause_t
        )
        draw_multi_custody_timelines(
            screen, font, per_cam_segments, cam_labels, AGENT_CAMERA_COLORS, custody_duration
        )
        draw_scoreboard(screen, font, scoreboard.summary())

        # claims panel only once there's something to claim
        if session.state != PLAYING:
            guess_text, correctness = _claims_display(session)
            draw_claims_panel(screen, font, guess_text, correctness)

        if session.state == PLAYING:
            hint = font.render(
                f"[{session.scenario.key}] {session.scenario.name}  speed={SPEED_LEVELS[speed_idx]:.0f}x"
                f"{'  [PAUSED]' if paused else ''}   return=ask now   1-3=jump to scenario",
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
            agent_narrations = None
            if session.per_agent_narrations:
                agent_narrations = [
                    (cam["name"], n["detail"], color)
                    for cam, n, color in zip(
                        MULTI_CAMERAS, session.per_agent_narrations, AGENT_CAMERA_COLORS
                    )
                ]
            draw_reveal_banner(
                screen, font, big_font, session.ground_truth_holder, hybrid_explanation, agent_narrations
            )

        pygame.display.flip()

    pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
