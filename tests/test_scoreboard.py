from game.scoreboard import GUESSERS, Scoreboard


def test_record_and_accuracy():
    sb = Scoreboard()
    sb.record("hybrid", True)
    sb.record("hybrid", False)
    sb.record("hybrid", True)
    assert sb.total["hybrid"] == 3
    assert sb.correct["hybrid"] == 2
    assert abs(sb.accuracy("hybrid") - (2 / 3)) < 1e-9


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
