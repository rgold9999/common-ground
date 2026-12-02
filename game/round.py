"""One round: play a scenario up to a random pause point, collect the three
automated guesses (the audience's guess is collected separately, live, by
the caller), then reveal ground truth so the caller can score it.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from sim.entities import BallState
from sim.scenarios import SCENARIOS, Scenario

from perception.config import PerceptionConfig
from perception.stream import DetectionStream

from belief.model import BeliefModel, BeliefQuery

from narrator.narrator import Narrator

from game.config import GameConfig
from game.guessers import belief_alone_guess, hybrid_guess, llm_alone_guess


@dataclass
class RoundResult:
    scenario_key: str
    scenario_name: str
    pause_t: float
    ground_truth_holder: str
    belief_query: BeliefQuery
    event_log: list[dict]
    automated_guesses: dict  # "belief_alone" / "llm_alone" / "hybrid" -> guess dict


def _pick_pause_t(scenario: Scenario, config: GameConfig, rng: random.Random) -> float:
    lo = scenario.duration_s * config.pause_min_frac
    hi = scenario.duration_s * config.pause_max_frac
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

    key = scenario_key or rng.choice(list(SCENARIOS.keys()))
    scenario = SCENARIOS[key]
    pause_t = _pick_pause_t(scenario, config, rng)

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
    ground_truth_holder = scenario.ball_at(pause_t).holder or "UNKNOWN"

    return RoundSetup(
        scenario_key=key,
        scenario=scenario,
        pause_t=pause_t,
        ground_truth_holder=ground_truth_holder,
        belief_query=belief_query,
        event_log=event_log,
    )


def compute_guesses(setup: RoundSetup, narrator: Narrator) -> dict:
    """The LLM-dependent half of a round, split out from prepare_round so a
    live UI can play the round out visually before paying for/waiting on
    any network call."""
    return {
        "belief_alone": belief_alone_guess(setup.belief_query),
        "llm_alone": llm_alone_guess(setup.event_log),
        "hybrid": hybrid_guess("Who has the ball?", setup.belief_query, narrator),
    }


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
