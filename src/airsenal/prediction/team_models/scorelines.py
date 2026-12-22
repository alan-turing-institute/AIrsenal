"""
Converting team model predictions to scoreline and outcome probabilities.

`PoissonScorelines` and `ConwayMaxwellScorelines` wrap a model that only predicts
expected goals, to give a distribution over goal counts. The spread of the first is
fixed by its mean, and the second has an extra parameter to control it.

`outcome_proba_from_scores` converts goal count distributions to win/draw/loss
probabilities, for models that treat the two teams' goals as independent.
`DixonColesTeamModel` does not need it, as bpl calculates these itself.
"""

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from scipy.special import gammaln
from scipy.stats import poisson

from airsenal.game.scoring import MAX_GOALS
from airsenal.prediction.protocols import (
    ExpectedGoalsTeamModel,
    ScorelineTeamModel,
    TeamFitData,
)


def outcome_proba_from_scores(
    model: ScorelineTeamModel,
    home_team: Sequence[str],
    away_team: Sequence[str],
    max_goals: int = MAX_GOALS,
) -> dict[str, np.ndarray]:
    """Win/draw/loss probabilities per fixture, from independent goal counts."""
    goals = np.arange(max_goals + 1)
    home_win, draw, away_win = [], [], []
    for home, away in zip(home_team, away_team, strict=True):
        # outer[h, a] = P(home scores h) * P(away scores a)
        outer = np.outer(
            model.predict_score_n_proba(goals, home, away, home=True),
            model.predict_score_n_proba(goals, away, home, home=False),
        )
        home_win.append(float(np.tril(outer, -1).sum()))
        draw.append(float(np.trace(outer)))
        away_win.append(float(np.triu(outer, 1).sum()))
    return {
        "home_win": np.array(home_win),
        "draw": np.array(draw),
        "away_win": np.array(away_win),
    }


class PoissonScorelines:
    """
    Adds a Poisson distribution over goal counts to a model that predicts a mean.

    To add an `ExpectedGoalsTeamModel` to `TEAM_MODELS`, wrap it in this class (or a
    similar one), as the table can only contain `ScorelineTeamModel`s.

    The probability of `max_goals` includes the probability of scoring more than
    that, so the probabilities sum to one.

    `model` is public because `tools/team_ratings.py` gets the attack and defence
    ratings from it.
    """

    def __init__(
        self, model: ExpectedGoalsTeamModel, max_goals: int = MAX_GOALS
    ) -> None:
        self.model = model
        self.max_goals = max_goals

    @property
    def teams(self) -> list[str] | None:
        return self.model.teams

    def describe_component(self) -> str:
        """The names of this wrapper and its model, for a run's record of its parts."""
        return f"{type(self).__name__}({type(self.model).__name__})"

    def fit(self, training_data: TeamFitData) -> "PoissonScorelines":
        self.model.fit(training_data)
        return self

    def add_new_team(self, team_name: str, **kwargs: Any) -> None:
        self.model.add_new_team(team_name, **kwargs)

    def predict_expected_goals(
        self, team: str, opponent: str, home: bool = True, **kwargs: Any
    ) -> float:
        """The wrapped model's prediction, unchanged."""
        return self.model.predict_expected_goals(team, opponent, home, **kwargs)

    def predict_score_n_proba(
        self,
        n: int | Iterable[int],
        team: str,
        opponent: str,
        home: bool = True,
        **kwargs: Any,
    ) -> np.ndarray:
        rate = self.model.predict_expected_goals(team, opponent, home, **kwargs)
        goals = np.atleast_1d(np.asarray(n))
        probability = np.where(
            goals < self.max_goals,
            poisson.pmf(np.clip(goals, 0, self.max_goals), rate),
            # the probability of max_goals or more, so the total sums to one
            poisson.sf(self.max_goals - 1, rate),
        )
        return np.where(goals >= 0, probability, 0.0).astype(float)

    def predict_outcome_proba(
        self, home_team: Sequence[str], away_team: Sequence[str]
    ) -> dict[str, np.ndarray]:
        return outcome_proba_from_scores(self, home_team, away_team, self.max_goals)


# The Conway-Maxwell-Poisson pmf is proportional to
# `rate ** n / factorial(n) ** dispersion`. A dispersion of one is exactly a Poisson,
# above one is narrower and below one is wider.
POISSON_DISPERSION = 1.0
# Premier League goals have a narrower spread than a Poisson. This was the best value
# on held-out data from 2324, 2425 and 2526, found with tools/tune_goal_dispersion.py;
# see docs/xg-models.md.
DEFAULT_GOAL_DISPERSION = 1.17
# Minimum mean goals, as the rate is undefined for a mean of zero. No team should
# ever be predicted to have zero expected goals in practice.
MIN_MEAN = 1e-6


def conway_maxwell_pmf(
    mean: np.ndarray | float, dispersion: float, max_goals: int = MAX_GOALS
) -> np.ndarray:
    """
    Conway-Maxwell-Poisson probabilities of 0 to `max_goals` goals, per mean.

    Parameterised by the mean rather than the rate, so changing the dispersion
    changes the spread but not the mean. The rate that gives each mean is found
    numerically.

    The distribution is truncated at `max_goals` and renormalised, and `mean` is the
    mean of the truncated distribution. For typical numbers of goals the difference
    this makes is of order 1e-7.

    Returns:
        One row per mean, each summing to one, of shape (n_means, max_goals + 1).
    """
    means = np.atleast_1d(np.asarray(mean, dtype=float)).ravel()
    counts = np.arange(max_goals + 1, dtype=float)
    log_factorial = gammaln(counts + 1.0)
    target = np.clip(means, MIN_MEAN, float(max_goals))

    def pmf_of(log_rate: np.ndarray) -> np.ndarray:
        logits = log_rate[:, None] * counts[None, :] - dispersion * log_factorial
        logits -= logits.max(axis=1, keepdims=True)
        weights = np.exp(logits)
        return np.asarray(weights / weights.sum(axis=1, keepdims=True), dtype=float)

    # Newton's method on the log rate, starting from the Poisson solution. The
    # derivative of the mean with respect to the log rate is the variance. This
    # converges in a few steps at any dispersion.
    log_rate = np.log(target)
    pmf = pmf_of(log_rate)
    for _ in range(32):
        predicted = pmf @ counts
        if np.abs(target - predicted).max() < 1e-12:
            break
        variance = pmf @ counts**2 - predicted**2
        log_rate = log_rate + np.clip(
            (target - predicted) / np.maximum(variance, 1e-12), -2.0, 2.0
        )
        pmf = pmf_of(log_rate)
    return pmf


class ConwayMaxwellScorelines(PoissonScorelines):
    """
    `PoissonScorelines`, but with a parameter for the spread of the goal counts.

    `dispersion` is one number for the whole league, tuned on held-out seasons
    rather than fitted with the model. Fitting both to the same matches would
    underestimate the spread.

    With `POISSON_DISPERSION` this is the same as `PoissonScorelines`, except for
    small differences in how the distribution is truncated at `max_goals`.
    """

    def __init__(
        self,
        model: ExpectedGoalsTeamModel,
        max_goals: int = MAX_GOALS,
        dispersion: float = DEFAULT_GOAL_DISPERSION,
    ) -> None:
        super().__init__(model, max_goals)
        self.dispersion = dispersion

    def predict_score_n_proba(
        self,
        n: int | Iterable[int],
        team: str,
        opponent: str,
        home: bool = True,
        **kwargs: Any,
    ) -> np.ndarray:
        mean = self.model.predict_expected_goals(team, opponent, home, **kwargs)
        pmf = conway_maxwell_pmf(mean, self.dispersion, self.max_goals)[0]
        goals = np.atleast_1d(np.asarray(n))
        # Goal counts above max_goals are given the probability of max_goals.
        probability = pmf[np.clip(goals, 0, self.max_goals)]
        return np.where(goals >= 0, probability, 0.0).astype(float)
