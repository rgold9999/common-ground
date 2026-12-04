"""One round: play a scenario up to a random pause point, collect the three
automated guesses (the audience's guess is collected separately, live, by
the caller), then reveal ground truth so the caller can score it.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from sim.entities import BallSnapshot, BallState
from sim.scenarios import SCENARIOS, Scenario

from perception.config import PerceptionConfig
from perception.stream import DetectionStream

from belief.model import UNKNOWN, BeliefModel, BeliefQuery

from narrator.narrator import Narrator

from game.config import GameConfig
from game.guessers import belief_alone_guess, hybrid_guess, llm_alone_guess

BACKPACK = "BACKPACK"

# The user played all 6 scenarios and asked to trim to 4: walk_behind (2)
# and concealed_ball (4) were the two flagged as showing too little ball
# movement to be engaging rounds. sim/scenarios.py and its tests are
# untouched -- this only changes which keys the game itself will pick
# randomly or offer, not what exists or what's validated.
PLAYABLE_SCENARIO_KEYS = ["1", "3", "5", "6"]


def ground_truth_label(ball: BallSnapshot) -> str:
    """The reveal-able truth for a paused moment: a named player, BACKPACK
    when the ball is genuinely hidden there (nobody holds it -- that's a
    distinct, knowable fact, not the same as "unclear"), or UNKNOWN only as
    a last-resort fallback that should not normally be reachable once a
    round is guaranteed to never pause mid-flight."""
    if ball.state == BallState.HIDDEN_CONTAINER:
        return BACKPACK
    return ball.holder or UNKNOWN


def guess_is_correct(guess: str, ground_truth: str) -> bool:
    """Exact match only. UNKNOWN used to be forgiven as "correct" whenever
    the truth was BACKPACK, on the reasoning that belief_alone/llm_alone/
    hybrid have no vocabulary to say "it's in the backpack" (they only
    ever output P1/P2/P3/UNKNOWN), so UNKNOWN was "the closest correct
    answer available to them." On reflection that's not honest scoring:
    an honest admission of not knowing is still not the same fact as "it's
    in the backpack," and crediting it as correct overstates these
    guessers' accuracy to anyone watching the scoreboard. A guesser that
    structurally cannot express the right answer should score as wrong on
    that round, not as secretly correct -- that gap in its vocabulary is
    itself a real, worth-showing limitation, not something to paper over."""
    return guess == ground_truth


@dataclass
class RoundResult:
    scenario_key: str
    scenario_name: str
    pause_t: float
    ground_truth_holder: str
    belief_query: BeliefQuery
    event_log: list[dict]
    automated_guesses: dict  # "belief_alone" / "llm_alone" / "hybrid" -> guess dict


def pick_target_pause_t(scenario: Scenario, config: GameConfig, rng: random.Random) -> float:
    """A default auto-pause time, never mid-flight. The live game UI also
    lets the presenter trigger the question earlier by hand; this is just
    the fallback if nobody does.

    Also never pauses before min_pass_events_before_pause completed ball
    movements, when the scenario has that many scripted -- otherwise a
    scenario with a long tail of passes (e.g. simple_passes' 30) could get
    cut short by pause_min_frac long before most of them ever happened.
    """
    lo = scenario.duration_s * config.pause_min_frac
    hi = scenario.duration_s * config.pause_max_frac
    if scenario.pass_events and config.min_pass_events_before_pause > 0:
        idx = min(config.min_pass_events_before_pause, len(scenario.pass_events)) - 1
        lo = max(lo, scenario.pass_events[idx].t_end)
    if scenario.conceal_events:
        # at least the first full conceal-then-reveal cycle must have
        # played out, not just the start of concealing
        lo = max(lo, scenario.conceal_events[0].t_end)
    if scenario.container_events:
        # the ball must have actually been retrieved, not just hidden
        lo = max(lo, scenario.container_events[0].t_end)
    hi = max(hi, lo)
    for _ in range(config.max_flight_rejection_attempts):
        t = rng.uniform(lo, hi)
        if scenario.ball_at(t).state != BallState.IN_FLIGHT:
            return t
    return lo  # extremely unlikely fallback: just avoid looping forever


@dataclass
class RoundSetup:
    """Everything deterministic about a round: which scenario, where it
    pauses, and what the belief model/event log look like at that moment.
    No LLM call happens here, so this is always fast and offline."""

    scenario_key: str
    scenario: Scenario
    pause_t: float
    ground_truth_holder: str
    belief_query: BeliefQuery
    event_log: list[dict]


def prepare_round(
    scenario_key: str | None = None,
    config: GameConfig | None = None,
    rng: random.Random | None = None,
) -> RoundSetup:
    config = config or GameConfig()
    rng = rng or random.Random()

    key = scenario_key or rng.choice(PLAYABLE_SCENARIO_KEYS)
    scenario = SCENARIOS[key]
    pause_t = pick_target_pause_t(scenario, config, rng)

    perception_config = PerceptionConfig()
    det_stream = DetectionStream(seed=scenario.seed, config=perception_config)
    belief = BeliefModel()
    event_log: list[dict] = []

    n_steps = int(pause_t / perception_config.tick_interval_s) + 1
    for i in range(n_steps):
        t = min(i * perception_config.tick_interval_s, pause_t)
        for event in det_stream.tick(t, scenario.snapshot_at(t)):
            event_log.append(event)
            belief.observe(event)

    # advance decay all the way to pause_t itself (the last tick is usually a
    # little before it), so this matches a live replay that keeps decaying
    # right up to pause_t
    belief.step(pause_t)
    belief_query = belief.query()
    ground_truth_holder = ground_truth_label(scenario.ball_at(pause_t))

    return RoundSetup(
        scenario_key=key,
        scenario=scenario,
        pause_t=pause_t,
        ground_truth_holder=ground_truth_holder,
        belief_query=belief_query,
        event_log=event_log,
    )


def guess_all(event_log: list[dict], belief_query: BeliefQuery, narrator: Narrator) -> dict:
    """The LLM-dependent half of a round: all three automated guessers,
    given whatever event log/belief state a round actually produced (either
    prepare_round's precomputed replay, or a live game's real-time one)."""
    return {
        "belief_alone": belief_alone_guess(belief_query),
        "llm_alone": llm_alone_guess(event_log),
        "hybrid": hybrid_guess("Who has the ball?", belief_query, narrator),
    }


def compute_guesses(setup: RoundSetup, narrator: Narrator) -> dict:
    """Convenience wrapper over guess_all for RoundSetup-based callers
    (prepare_round's precomputed, non-interactive path)."""
    return guess_all(setup.event_log, setup.belief_query, narrator)


def play_round(
    scenario_key: str | None = None,
    config: GameConfig | None = None,
    rng: random.Random | None = None,
    narrator: Narrator | None = None,
) -> RoundResult:
    """Convenience all-in-one entry point (used by tests/non-interactive
    callers); the live game UI uses prepare_round + compute_guesses instead
    so it can show the scenario playing before any LLM call happens."""
    narrator = narrator or Narrator()
    setup = prepare_round(scenario_key, config, rng)
    automated_guesses = compute_guesses(setup, narrator)

    return RoundResult(
        scenario_key=setup.scenario_key,
        scenario_name=setup.scenario.name,
        pause_t=setup.pause_t,
        ground_truth_holder=setup.ground_truth_holder,
        belief_query=setup.belief_query,
        event_log=setup.event_log,
        automated_guesses=automated_guesses,
    )
