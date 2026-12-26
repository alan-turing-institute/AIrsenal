"""The scores a model can be given, each of which can be added over many datasets."""

import math
from dataclasses import dataclass, field, fields, replace
from typing import Self

import numpy as np


@dataclass(frozen=True)
class _Summable:
    """A score that can be added to another, to give the score over both datasets."""

    def __add__(self, other: Self) -> Self:
        return replace(
            self,
            **{
                f.name: getattr(self, f.name) + getattr(other, f.name)
                for f in fields(self)
            },
        )


@dataclass(frozen=True)
class ModelScore(_Summable):
    """
    The log probability a model gave to what actually happened.

    Higher (less negative) is better. Only comparable with other scores over the
    same observations.
    """

    total_log_probability: float = 0.0
    n_observations: int = 0
    # Observations that could not be scored, e.g. a fixture with no result, or a player
    # the model was not fitted for.
    n_skipped: int = 0

    @property
    def mean_log_probability(self) -> float:
        """The per-observation score, which is more comparable across sample sizes."""
        if not self.n_observations:
            return 0.0
        return self.total_log_probability / self.n_observations


@dataclass(frozen=True)
class PointsScore(_Summable):
    """
    How close predicted points came to what players actually scored.

    Unlike `ModelScore` this only needs predicted points, so it can be used for any
    points model, whether or not it is probabilistic.

    Lower is better for the errors, and higher is better for the rank correlation,
    so there is no single number to rank models by. Only comparable with other scores
    over the same observations.
    """

    total_absolute_error: float = 0.0
    total_squared_error: float = 0.0
    n_observations: int = 0
    # The same error, but only over performances where the player appeared. Most
    # non-appearances are correctly predicted to score zero, which makes
    # `mean_absolute_error` much lower than the error for players likely to be picked
    # in a squad - see `mean_absolute_error_played`.
    total_absolute_error_played: float = 0.0
    n_played: int = 0
    # Observations that could not be scored: predictions with no matching performance,
    # and performances with no matching prediction. If this is large, the errors may
    # be based on very few players.
    n_skipped: int = 0
    # Summed over groups of players rather than observations, as each correlation is for
    # a group: all the players in one evaluation window, for `backtest_points`.
    total_rank_correlation: float = 0.0
    n_ranked: int = 0

    @property
    def mean_absolute_error(self) -> float:
        """The per-observation error, in points."""
        if not self.n_observations:
            return 0.0
        return self.total_absolute_error / self.n_observations

    @property
    def mean_absolute_error_played(self) -> float:
        """
        The per-observation error over players who appeared, in points.

        This is more sensitive than `mean_absolute_error`, where around 60% of
        observations are players who did not appear and were predicted to score
        zero. A change that only affects players who appear changes this by around
        2.5 times as much.
        """
        if not self.n_played:
            return 0.0
        return self.total_absolute_error_played / self.n_played

    @property
    def root_mean_squared_error(self) -> float:
        """Like `mean_absolute_error`, but large errors count for more."""
        if not self.n_observations:
            return 0.0
        return float(np.sqrt(self.total_squared_error / self.n_observations))

    @property
    def mean_rank_correlation(self) -> float:
        """
        Average Spearman correlation between predicted and actual points.

        Zero when nothing could be ranked. This is the most relevant metric for
        optimizing transfers, where the order of the players matters more than their
        exact points.
        """
        if not self.n_ranked:
            return 0.0
        return self.total_rank_correlation / self.n_ranked


@dataclass(frozen=True)
class MinutesScore(_Summable):
    """
    How well a minutes model predicted how long players were on the pitch.

    `mean_absolute_error` is the error in minutes. `band_accuracy` and
    `mean_log_probability` are for predicting which of `MINUTES_BANDS` a player will
    be in, as that is what matters for FPL points.

    `brier_score` is for the bands too, and is the best one for comparing models, as it
    uses the predicted probabilities but isn't dominated by `n_impossible`.
    """

    total_absolute_error: float = 0.0
    total_squared_error: float = 0.0
    total_brier_score: float = 0.0
    n_observations: int = 0
    n_correct_band: int = 0
    total_log_probability: float = 0.0
    # Performances the model gave zero probability, which are scored using
    # `MIN_PROBABILITY` instead. This can be common for models that sample past
    # appearances. Each one reduces the total log score by about 27, so consider this
    # when interpreting `mean_log_probability`.
    n_impossible: int = 0
    # Performances that could not be scored, e.g. an unknown player, or a fixture with
    # no gameweek.
    n_skipped: int = 0

    @property
    def mean_absolute_error(self) -> float:
        """The per-performance error, in minutes."""
        if not self.n_observations:
            return 0.0
        return self.total_absolute_error / self.n_observations

    @property
    def root_mean_squared_error(self) -> float:
        """The typical error, in minutes, with more weight on large ones."""
        if not self.n_observations:
            return 0.0
        return math.sqrt(self.total_squared_error / self.n_observations)

    @property
    def brier_score(self) -> float:
        """The squared error of the band probabilities. Lower is better."""
        if not self.n_observations:
            return 0.0
        return self.total_brier_score / self.n_observations

    @property
    def impossible_fraction(self) -> float:
        """The fraction of performances the model gave zero probability."""
        if not self.n_observations:
            return 0.0
        return self.n_impossible / self.n_observations

    @property
    def band_accuracy(self) -> float:
        """The fraction of performances where the most likely band was correct."""
        if not self.n_observations:
            return 0.0
        return self.n_correct_band / self.n_observations

    @property
    def mean_log_probability(self) -> float:
        """
        The mean log probability given to the band each player was actually in.

        Like `ModelScore`, higher is better. Being uncertain about a rotation risk
        scores better than being confidently wrong.
        """
        if not self.n_observations:
            return 0.0
        return self.total_log_probability / self.n_observations


@dataclass(frozen=True)
class InvolvementScore(_Summable):
    """
    The error in a player model's predictions of goals and assists.

    Uses the same predictions as `score_player_model`, but calculates an error rather
    than a log probability, so it can also be used for models that are not
    probabilistic. Lower is better.

    The predictions are calculated using the actual minutes played and goals the team
    scored, so this only measures the error in each player's share of the goals. This
    means models that predict minutes differently can still be compared.
    """

    total_absolute_error_goals: float = 0.0
    total_absolute_error_assists: float = 0.0
    n_observations: int = 0
    # Performances that could not be scored: the model was not fitted for the player,
    # the team did not score, or the player did not appear.
    n_skipped: int = 0

    @property
    def mean_absolute_error_goals(self) -> float:
        """The per-performance error in goals scored."""
        if not self.n_observations:
            return 0.0
        return self.total_absolute_error_goals / self.n_observations

    @property
    def mean_absolute_error_assists(self) -> float:
        """The per-performance error in assists."""
        if not self.n_observations:
            return 0.0
        return self.total_absolute_error_assists / self.n_observations


@dataclass(frozen=True)
class ErrorScore(_Summable):
    """Mean absolute error over some number of observations. Lower is better."""

    total_absolute_error: float = 0.0
    n_observations: int = 0

    @property
    def mean_absolute_error(self) -> float:
        if not self.n_observations:
            return 0.0
        return self.total_absolute_error / self.n_observations


@dataclass(frozen=True)
class BreakdownScore:
    """
    Scores for each part of a set of predictions.

    `points` is always present. The others depend on what the model reports, so a
    model that only predicts total points is only scored on the total.
    """

    points: PointsScore = field(default_factory=PointsScore)
    minutes: ErrorScore | None = None
    involvement: InvolvementScore | None = None
    components: dict[str, ErrorScore] | None = None

    def __add__(self, other: "BreakdownScore") -> "BreakdownScore":
        components: dict[str, ErrorScore] | None = None
        if self.components is not None or other.components is not None:
            components = dict(self.components or {})
            for name, score in (other.components or {}).items():
                components[name] = components.get(name, ErrorScore()) + score
        return BreakdownScore(
            points=self.points + other.points,
            minutes=_add_optional(self.minutes, other.minutes),
            involvement=_add_optional(self.involvement, other.involvement),
            components=components,
        )


def _add_optional[ScoreT: (ErrorScore, InvolvementScore)](
    left: ScoreT | None, right: ScoreT | None
) -> ScoreT | None:
    """Add two scores where either may be None. Returns None if both are."""
    if left is None:
        return right
    if right is None:
        return left
    return left + right
