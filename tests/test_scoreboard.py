from game.scoreboard import GUESSERS, Scoreboard


def test_record_and_accuracy():
    sb = Scoreboard()
    sb.record("belief_alone", True)
    sb.record("belief_alone", False)
    sb.record("belief_alone", True)
    assert sb.total["belief_alone"] == 3
    assert sb.correct["belief_alone"] == 2
    assert abs(sb.accuracy("belief_alone") - (2 / 3)) < 1e-9


def test_accuracy_is_zero_with_no_rounds():
    sb = Scoreboard()
    assert sb.accuracy("audience") == 0.0


def test_summary_covers_all_guessers():
    sb = Scoreboard()
    sb.record("hybrid", True)
    summary = sb.summary()
    assert {row["guesser"] for row in summary} == set(GUESSERS)
    hybrid_row = next(r for r in summary if r["guesser"] == "hybrid")
    assert hybrid_row["correct"] == 1
    assert hybrid_row["total"] == 1
    assert hybrid_row["accuracy"] == 1.0
