import random

from sim.entities import BallState
from sim.scenarios import SCENARIOS

from belief.model import BeliefModel

from narrator.narrator import Narrator

from game.config import GameConfig
from game.round import pick_target_pause_t, play_round, prepare_round


def test_play_round_returns_valid_structure(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    narrator = Narrator(use_llm=False)
    for key in SCENARIOS:
        result = play_round(scenario_key=key, rng=random.Random(1), narrator=narrator)
        assert result.scenario_key == key
        assert 0.0 < result.pause_t < SCENARIOS[key].duration_s
        # "UNKNOWN" is the truthful answer whenever the pause lands while
        # the ball is genuinely hidden in a container (scenario 5): nobody
        # is holding it, so that's a real, scoreable ground truth, not a
        # failure to determine one.
        assert result.ground_truth_holder in {"P1", "P2", "P3", "UNKNOWN"}
        assert set(result.automated_guesses.keys()) == {"belief_alone", "llm_alone", "hybrid"}
        for guess in result.automated_guesses.values():
            assert guess["guess"] in {"P1", "P2", "P3", "UNKNOWN"}


def test_pause_t_never_lands_mid_flight(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    narrator = Narrator(use_llm=False)
    scenario = SCENARIOS["1"]  # has 30 passes, so plenty of flight windows to avoid
    for seed in range(30):
        result = play_round(
            scenario_key="1", rng=random.Random(seed), narrator=narrator
        )
        assert scenario.ball_at(result.pause_t).state != BallState.IN_FLIGHT


def test_pause_t_shows_at_least_the_minimum_pass_count():
    """A round must not be allowed to auto-pause so early that it cuts off
    well before min_pass_events_before_pause completed ball movements --
    otherwise a scenario with many scripted passes (e.g. simple_passes'
    30) could get cut short long before most of them ever played out."""
    config = GameConfig()
    scenario = SCENARIOS["1"]
    for seed in range(20):
        t = pick_target_pause_t(scenario, config, random.Random(seed))
        passes_done = sum(1 for pe in scenario.pass_events if pe.t_end <= t)
        assert passes_done >= config.min_pass_events_before_pause


def test_ground_truth_matches_scenario_at_pause_t(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    narrator = Narrator(use_llm=False)
    result = play_round(scenario_key="2", rng=random.Random(7), narrator=narrator)
    scenario = SCENARIOS["2"]
    assert result.ground_truth_holder == scenario.ball_at(result.pause_t).holder


def test_random_scenario_choice_when_key_omitted(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    narrator = Narrator(use_llm=False)
    result = play_round(rng=random.Random(42), narrator=narrator)
    assert result.scenario_key in SCENARIOS


def test_live_replay_of_event_log_matches_precomputed_belief_query():
    """game/run_game.py's live view replays setup.event_log into a fresh
    BeliefModel in real time, then advances it to pause_t. That must land
    on the exact same belief state prepare_round already computed, or the
    audience would see different numbers live than what gets scored."""
    for seed in range(10):
        setup = prepare_round(rng=random.Random(seed))

        live_belief = BeliefModel()
        for event in setup.event_log:
            live_belief.observe(event)
        live_belief.step(setup.pause_t)

        live_query = live_belief.query()
        assert live_query.distribution == setup.belief_query.distribution
        assert live_query.top_holder == setup.belief_query.top_holder
        assert live_query.top_prob == setup.belief_query.top_prob
