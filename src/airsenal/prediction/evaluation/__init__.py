"""
Scoring a fitted model against what actually happened.

There are two main metrics. `ModelScore` is the log probability a single team or
player model gave to what actually happened. It is always negative, higher is
better, and scores can only be compared if they are for the same matches.
`PointsScore` is the error in the predicted points, so it evaluates the whole points
calculation, and works for models that are not probabilistic.

The `mean_absolute_error` in a replay is different again: it is the error for the
squad the optimizer chose, rather than for every player.
"""

from airsenal.prediction.evaluation.backtest import (
    backtest_breakdown,
    backtest_minutes_model,
    backtest_player_model,
    backtest_points,
    backtest_team_model,
)
from airsenal.prediction.evaluation.scores import (
    BreakdownScore,
    ErrorScore,
    InvolvementScore,
    MinutesScore,
    ModelScore,
    PointsScore,
)
from airsenal.prediction.evaluation.scoring import (
    MINUTES_BANDS,
    involvement_error,
    minutes_band,
    player_outcome_probability,
    score_involvement_error,
    score_minutes_model,
    score_player_model,
    score_points_predictions,
    score_prediction_breakdown,
    score_team_model,
    team_goals_in,
)

__all__ = [
    "MINUTES_BANDS",
    "BreakdownScore",
    "ErrorScore",
    "InvolvementScore",
    "MinutesScore",
    "ModelScore",
    "PointsScore",
    "backtest_breakdown",
    "backtest_minutes_model",
    "backtest_player_model",
    "backtest_points",
    "backtest_team_model",
    "involvement_error",
    "minutes_band",
    "player_outcome_probability",
    "score_involvement_error",
    "score_minutes_model",
    "score_player_model",
    "score_points_predictions",
    "score_prediction_breakdown",
    "score_team_model",
    "team_goals_in",
]
