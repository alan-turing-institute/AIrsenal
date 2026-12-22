"""
Tests for the goal involvements predicted by player models, and scoring their error.

The error can be used to score models that don't predict probabilities, which can't be
scored by log probability.
"""

import numpy as np
import pandas as pd
import pytest

from airsenal.prediction.evaluation import (
    InvolvementScore,
    score_involvement_error,
)
from airsenal.prediction.player_models import ConstantPlayerModel
from airsenal.prediction.protocols import PlayerInvolvement


def involvement(prob_score=0.2, prob_assist=0.3, player_ids=(1,)):
    n = len(player_ids)
    return PlayerInvolvement(
        player_ids=np.array(player_ids),
        prob_score=np.full(n, prob_score),
        prob_assist=np.full(n, prob_assist),
        prob_neither=np.full(n, 1.0 - prob_score - prob_assist),
    )


def test_probabilities_must_sum_to_one():
    """For each goal a player either scores, assists or does neither."""
    with pytest.raises(ValueError, match="sum to"):
        PlayerInvolvement(
            player_ids=np.array([7]),
            prob_score=np.array([0.5]),
            prob_assist=np.array([0.5]),
            prob_neither=np.array([0.5]),
        )


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError, match="Mismatched lengths"):
        PlayerInvolvement(
            player_ids=np.array([1, 2]),
            prob_score=np.array([0.1]),
            prob_assist=np.array([0.1]),
            prob_neither=np.array([0.8]),
        )


def test_empty_involvement_is_valid():
    """A position with no players is not an error."""
    empty = PlayerInvolvement(
        player_ids=np.array([]),
        prob_score=np.array([]),
        prob_assist=np.array([]),
        prob_neither=np.array([]),
    )
    assert len(empty.as_dict()["player_id"]) == 0


def test_model_returns_player_involvement():
    model = ConstantPlayerModel().fit(
        {
            "player_ids": np.array([1, 2, 3]),
            "nplayer": 3,
            "nmatch": 1,
            "minutes": np.full((3, 1), 90),
            "y": np.zeros((3, 1, 3), dtype=int),
            "alpha": np.array([1.0, 1.0, 1.0]),
            "time_diff": np.zeros((3, 1)),
        }
    )
    result = model.predict_involvement()
    assert isinstance(result, PlayerInvolvement)
    assert set(result.as_dict()) == {
        "player_id",
        "prob_score",
        "prob_assist",
        "prob_neither",
    }


def frame(prob_score, prob_assist, player_id=1):
    return pd.DataFrame(
        {"prob_score": [prob_score], "prob_assist": [prob_assist]},
        index=pd.Index([player_id], name="player_id"),
    )


class Performance:
    """The parts of a PlayerScore used to score involvements."""

    def __init__(self, goals, assists, minutes, team_goals, player_id=1):
        self.player_id = player_id
        self.goals = goals
        self.assists = assists
        self.minutes = minutes
        self.opponent = "AWAY"
        self.fixture = type("F", (), {"home_team": "AWAY", "away_team": "HOME"})()
        self.result = type("R", (), {"away_score": team_goals, "home_score": 0})()


def test_perfect_prediction_has_no_error():
    """A player predicted to score a third of the goals scores one out of three."""
    score = score_involvement_error(
        frame(prob_score=1 / 3, prob_assist=0.0),
        [Performance(goals=1, assists=0, minutes=90, team_goals=3)],
    )
    assert score.n_observations == 1
    assert score.mean_absolute_error_goals == pytest.approx(0.0)


def test_error_uses_actual_minutes():
    """
    The error doesn't depend on the predicted minutes.

    If a player is predicted to score all their team's goals, but plays 45 minutes of a
    match where they score two, the player is expected to score one.
    """
    score = score_involvement_error(
        frame(prob_score=1.0, prob_assist=0.0),
        [Performance(goals=1, assists=0, minutes=45, team_goals=2)],
    )
    assert score.mean_absolute_error_goals == pytest.approx(0.0)


def test_goals_and_assists_are_scored_separately():
    score = score_involvement_error(
        frame(prob_score=0.0, prob_assist=0.5),
        [Performance(goals=0, assists=0, minutes=90, team_goals=2)],
    )
    assert score.mean_absolute_error_goals == pytest.approx(0.0)
    assert score.mean_absolute_error_assists == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("goals", "assists", "minutes", "team_goals"),
    [(0, 0, 90, 0), (0, 0, 0, 2)],
)
def test_skipped_if_no_team_goals_or_no_minutes(goals, assists, minutes, team_goals):
    """Either the team didn't score, or the player didn't play."""
    score = score_involvement_error(
        frame(prob_score=0.5, prob_assist=0.0),
        [Performance(goals, assists, minutes, team_goals)],
    )
    assert score.n_observations == 0
    assert score.n_skipped == 1


def test_unknown_player_is_skipped():
    score = score_involvement_error(
        frame(prob_score=0.5, prob_assist=0.0, player_id=1),
        [Performance(goals=1, assists=0, minutes=90, team_goals=1, player_id=999)],
    )
    assert score.n_observations == 0
    assert score.n_skipped == 1


def test_scores_can_be_added():
    total = InvolvementScore(1.0, 2.0, 1, 0) + InvolvementScore(3.0, 4.0, 3, 2)
    assert total.n_observations == 4
    assert total.n_skipped == 2
    assert total.mean_absolute_error_goals == pytest.approx(1.0)
    assert total.mean_absolute_error_assists == pytest.approx(1.5)


def test_empty_score_is_zero():
    empty = InvolvementScore()
    assert empty.mean_absolute_error_goals == 0.0
    assert empty.mean_absolute_error_assists == 0.0
