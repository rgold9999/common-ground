import random

from sim.entities import BallState
from sim.scenarios import SCENARIOS

from belief.model import BeliefModel

from narrator.narrator import Narrator

from game.config import GameConfig
from game.round import (
    BACKPACK,
    PLAYABLE_SCENARIO_KEYS,
    ground_truth_label,
    guess_is_correct,
    pick_target_pause_t,
    play_round,
    prepare_round,
)


def test_play_round_returns_valid_structure(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    narrator = Narrator(use_llm=False)
    for key in SCENARIOS:
        result = play_round(scenario_key=key, rng=random.Random(1), narrator=narrator)
        assert result.scenario_key == key
        assert 0.0 < result.pause_t < SCENARIOS[key].duration_s
        # "BACKPACK" is the truthful answer whenever the pause lands while
        # the ball is genuinely hidden in the container (scenario 5):
        # nobody is holding it, so that's a real, distinct, scoreable
        # ground truth, not the same as "unclear".
        assert result.ground_truth_holder in {"P1", "P2", "P3", "UNKNOWN", BACKPACK}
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


def test_random_scenario_choice_never_picks_the_dropped_scenarios(monkeypatch):
    """walk_behind (2) and concealed_ball (4) were dropped from the game's
    rotation per user feedback (too little ball movement to be engaging
    rounds); they still exist in sim/scenarios.py and are still directly
    selectable/tested there, just never chosen at random for a round."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    narrator = Narrator(use_llm=False)
    seen_keys = set()
    for seed in range(50):
        result = play_round(rng=random.Random(seed), narrator=narrator)
        seen_keys.add(result.scenario_key)
    assert seen_keys == set(PLAYABLE_SCENARIO_KEYS)
    assert "2" not in seen_keys
    assert "4" not in seen_keys


def test_ground_truth_label_is_backpack_when_ball_hidden_in_container():
    scenario = SCENARIOS["5"]
    ball = scenario.ball_at(18.0)  # inside the first hide window (15-24)
    assert ground_truth_label(ball) == BACKPACK


def test_ground_truth_label_is_holder_when_held():
    scenario = SCENARIOS["5"]
    ball = scenario.ball_at(2.0)
    assert ground_truth_label(ball) == "P1"


def test_guess_is_correct_exact_match():
    assert guess_is_correct("P1", "P1") is True
    assert guess_is_correct("P2", "P1") is False
    assert guess_is_correct(BACKPACK, BACKPACK) is True


def test_guess_is_correct_does_not_forgive_unknown_for_backpack():
    # UNKNOWN used to be scored as correct whenever the truth was
    # BACKPACK, on the reasoning that belief_alone/llm_alone/hybrid have
    # no vocabulary to say "it's in the backpack" -- but an honest "I
    # don't know" is still not the same fact as "it's in the backpack",
    # and crediting it as correct overstated these guessers' accuracy.
    assert guess_is_correct("UNKNOWN", BACKPACK) is False
    assert guess_is_correct(BACKPACK, "UNKNOWN") is False
    assert guess_is_correct(BACKPACK, "P1") is False
    assert guess_is_correct("UNKNOWN", "P1") is False
    assert guess_is_correct("UNKNOWN", "UNKNOWN") is True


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
