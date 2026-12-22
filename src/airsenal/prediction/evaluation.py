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

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, fields, replace
from math import lgamma
from typing import Self

import numpy as np
import pandas as pd
from sqlalchemy.orm.session import Session

from airsenal.core.logging import get_logger
from airsenal.db.models import Fixture, PlayerPrediction, PlayerScore
from airsenal.db.queries.fixtures import get_fixtures_for_gameweeks
from airsenal.db.queries.predictions import get_predictions_for_gameweeks
from airsenal.db.queries.scores import get_player_scores_for_gameweeks
from airsenal.game.enums import Position
from airsenal.game.scoring import MAX_GOALS, MIN_MINUTES_FULL
from airsenal.prediction.point_components import actual_component_points
from airsenal.prediction.protocols import (
    MinutesModel,
    MinutesRequest,
    PlayerModel,
    PointsFitRequest,
    PointsModel,
    PointsPrediction,
    PointsRequest,
    ScorelineTeamModel,
)

logger = get_logger(__name__)

# The minimum probability used in log scores. Without it, any model that gives zero
# probability to something that happened would score minus infinity, and such models
# could not be compared.
MIN_PROBABILITY = 1e-12

# The minimum number of observations needed to calculate a rank correlation. With only
# two, the ranking is either completely right or completely wrong.
MIN_RANKED = 3

# The ranges of minutes that matter for FPL points: zero for not playing, one point for
# playing, and two (plus any clean sheet points) from `MIN_MINUTES_FULL`.
MINUTES_BANDS = (
    (0.0, 1.0),
    (1.0, float(MIN_MINUTES_FULL)),
    (float(MIN_MINUTES_FULL), float("inf")),
)


def _log(probability: float) -> float:
    return float(np.log(max(probability, MIN_PROBABILITY)))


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
    """

    total_absolute_error: float = 0.0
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
    def impossible_fraction(self) -> float:
        """The fraction of performances the model gave zero probability."""
        if not self.n_observations:
            return 0.0
        return self.n_impossible / self.n_observations

    @property
    def band_accuracy(self) -> float:
        """The fraction of performances where the predicted band was correct."""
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


def minutes_band(minutes: float) -> int:
    """Which of `MINUTES_BANDS` these minutes fall in."""
    for index, (low, high) in enumerate(MINUTES_BANDS):
        if low <= minutes < high:
            return index
    msg = f"{minutes} minutes is in no band"
    raise ValueError(msg)


def score_team_model(
    model: ScorelineTeamModel, fixtures: Iterable[Fixture], max_goals: int = MAX_GOALS
) -> ModelScore:
    """
    How well `model` predicted the scorelines of `fixtures` that have been played.

    Each side's goal count is scored against that side's marginal distribution,
    from `predict_score_n_proba`.

    Args:
        max_goals: Goal counts above this are scored as this many goals, as the
            model may not predict probabilities for unusually high scores.
    """
    goals = np.arange(max_goals + 1)
    total = 0.0
    scored = 0
    skipped = 0
    for fixture in fixtures:
        if fixture.result is None:
            skipped += 1
            continue
        home_goals = min(int(fixture.result.home_score), max_goals)
        away_goals = min(int(fixture.result.away_score), max_goals)
        home_probs = np.asarray(
            model.predict_score_n_proba(
                goals, fixture.home_team, fixture.away_team, home=True
            )
        ).ravel()
        away_probs = np.asarray(
            model.predict_score_n_proba(
                goals, fixture.away_team, fixture.home_team, home=False
            )
        ).ravel()
        total += _log(float(home_probs[home_goals])) + _log(
            float(away_probs[away_goals])
        )
        scored += 1
    return ModelScore(
        total_log_probability=total, n_observations=scored, n_skipped=skipped
    )


def player_outcome_probability(
    goals: int,
    assists: int,
    team_goals: int,
    minutes: int,
    probabilities: Sequence[float],
) -> float:
    """
    The model's probability of a player's actual goals and assists in one match.

    The three fitted probabilities are per goal and for a full match, so they are
    scaled by the fraction of the match played. Returns 1.0, which has no effect on
    a log score, when the team did not score or the player did not appear.
    """
    if team_goals <= 0 or minutes <= 0:
        return 1.0
    neither = team_goals - goals - assists
    if neither < 0:
        # data errors and own goals can cause this
        return 1.0
    played = min(minutes, 90) / 90.0
    prob_score = played * probabilities[0]
    prob_assist = played * probabilities[1]
    prob_neither = 1.0 - prob_score - prob_assist
    if prob_neither < 0:
        return MIN_PROBABILITY
    # multinomial pmf
    log_coefficient = (
        lgamma(team_goals + 1)
        - lgamma(goals + 1)
        - lgamma(assists + 1)
        - lgamma(neither + 1)
    )
    log_p = (
        log_coefficient
        + goals * _log(prob_score)
        + assists * _log(prob_assist)
        + neither * _log(prob_neither)
    )
    return float(np.exp(log_p))


def team_goals_in(score: PlayerScore) -> int:
    """How many goals this player's own team scored in the match."""
    if score.fixture.home_team == score.opponent:
        return int(score.result.away_score)
    if score.fixture.away_team == score.opponent:
        return int(score.result.home_score)
    msg = f"opponent {score.opponent} is not in fixture {score.fixture}"
    raise ValueError(msg)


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


def _probabilities_by_player(
    probabilities: pd.DataFrame, columns: Sequence[str]
) -> dict[int, list[float]]:
    """The named columns of a fitted player frame, keyed by player id."""
    return {
        int(player_id): [float(value) for value in row]
        for player_id, row in zip(
            probabilities.index,
            np.asarray(probabilities[list(columns)], dtype=float),
            strict=True,
        )
    }


def score_involvement_error(
    probabilities: pd.DataFrame, player_scores: Iterable[PlayerScore]
) -> InvolvementScore:
    """
    The error in a player model's shares, given the actual minutes and team goals.

    Args:
        probabilities: What `fit_player_data` returns - one row per player id,
            with prob_score, prob_assist and prob_neither.
    """
    shares = _probabilities_by_player(probabilities, ["prob_score", "prob_assist"])
    total = InvolvementScore()
    for ps in player_scores:
        if ps.player_id not in shares:
            total += InvolvementScore(n_skipped=1)
            continue
        prob_score, prob_assist = shares[ps.player_id]
        total += involvement_error(prob_score, prob_assist, ps)
    return total


def involvement_error(
    prob_score: float, prob_assist: float, score: PlayerScore
) -> InvolvementScore:
    """
    The error in one player's shares, given the actual minutes and team goals.

    Performances where the team did not score or the player did not appear are
    skipped, as they can't be used to evaluate the player's share of goals.
    """
    team_goals = team_goals_in(score)
    if team_goals <= 0 or not score.minutes:
        return InvolvementScore(n_skipped=1)
    played = min(int(score.minutes), 90) / 90.0
    return InvolvementScore(
        total_absolute_error_goals=abs(
            played * prob_score * team_goals - int(score.goals or 0)
        ),
        total_absolute_error_assists=abs(
            played * prob_assist * team_goals - int(score.assists or 0)
        ),
        n_observations=1,
    )


def score_player_model(
    probabilities: pd.DataFrame, player_scores: Iterable[PlayerScore]
) -> ModelScore:
    """
    How well a fitted player model predicted who scored and assisted.

    Args:
        probabilities: What `fit_player_data` returns - one row per player id,
            with prob_score, prob_assist and prob_neither.
        player_scores: The performances to score against. Players who are not in
            `probabilities` are skipped, as are matches where the player's team did
            not score or the player did not appear.
    """
    by_player = _probabilities_by_player(
        probabilities, ["prob_score", "prob_assist", "prob_neither"]
    )

    total = 0.0
    scored = 0
    skipped = 0
    for ps in player_scores:
        if ps.player_id not in by_player:
            skipped += 1
            continue
        team_goals = team_goals_in(ps)
        if team_goals <= 0 or not ps.minutes:
            skipped += 1
            continue
        total += _log(
            player_outcome_probability(
                goals=int(ps.goals or 0),
                assists=int(ps.assists or 0),
                team_goals=team_goals,
                minutes=int(ps.minutes),
                probabilities=by_player[ps.player_id],
            )
        )
        scored += 1
    return ModelScore(
        total_log_probability=total, n_observations=scored, n_skipped=skipped
    )


def _rank_correlation(predicted: np.ndarray, actual: np.ndarray) -> float | None:
    """
    Spearman correlation between predicted and actual points, or None if undefined.

    Undefined for fewer than `MIN_RANKED` observations, or if every player has the
    same predicted points or the same actual points.
    """
    if len(predicted) < MIN_RANKED:
        return None
    predicted_ranks = pd.Series(predicted).rank().to_numpy()
    actual_ranks = pd.Series(actual).rank().to_numpy()
    if predicted_ranks.std() == 0.0 or actual_ranks.std() == 0.0:
        return None
    return float(np.corrcoef(predicted_ranks, actual_ranks)[0, 1])


def score_points_predictions(
    predictions: Iterable[PlayerPrediction],
    player_scores: Iterable[PlayerScore],
) -> PointsScore:
    """
    How close a run's predictions came to the points the players actually scored.

    Matched on player and fixture, so a double gameweek counts as two observations
    rather than one.

    Args:
        predictions: Rows a prediction run wrote, from
            `get_predictions_for_gameweeks`.
        player_scores: The performances to score against. Predictions and
            performances without a match are skipped rather than treated as zero,
            e.g. because the fixture has not been played, or the player was not in
            the matchday squad.

    Returns:
        The errors over all matched observations, and over only those where the
        player appeared, and one rank correlation over everything passed in.
    """
    actual = {
        (score.player_id, score.fixture_id): (float(score.points), int(score.minutes))
        for score in player_scores
    }
    predicted_points: list[float] = []
    actual_points: list[float] = []
    played: list[bool] = []
    matched: set[tuple[int, int]] = set()
    skipped = 0
    for prediction in predictions:
        key = (prediction.player_id, prediction.fixture_id)
        if key not in actual:
            skipped += 1
            continue
        matched.add(key)
        points, minutes = actual[key]
        predicted_points.append(float(prediction.predicted_points))
        actual_points.append(points)
        played.append(minutes > 0)
    skipped += len(set(actual) - matched)

    predicted_array = np.asarray(predicted_points, dtype=float)
    actual_array = np.asarray(actual_points, dtype=float)
    errors = predicted_array - actual_array
    appeared = np.asarray(played, dtype=bool)
    correlation = _rank_correlation(predicted_array, actual_array)
    return PointsScore(
        total_absolute_error=float(np.abs(errors).sum()),
        total_squared_error=float(np.square(errors).sum()),
        n_observations=len(predicted_points),
        total_absolute_error_played=float(np.abs(errors[appeared]).sum()),
        n_played=int(appeared.sum()),
        n_skipped=skipped,
        total_rank_correlation=0.0 if correlation is None else correlation,
        n_ranked=0 if correlation is None else 1,
    )


def _windows_with_performances(
    horizon: int, gameweeks: Sequence[int], season: str, dbsession: Session
) -> Iterator[tuple[int, list[int], list[PlayerScore]]]:
    """
    Yield each gameweek, the `horizon` gameweeks starting from it, and performances.

    Gameweeks with no performances in the window are logged and skipped.
    """
    for gameweek in gameweeks:
        evaluation_gameweeks = list(range(gameweek, gameweek + horizon))
        player_scores = get_player_scores_for_gameweeks(
            evaluation_gameweeks, season=season, dbsession=dbsession
        )
        if not player_scores:
            logger.info("No performances for %s GW%s, skipping", season, gameweek)
            continue
        yield gameweek, evaluation_gameweeks, player_scores


def backtest_team_model(
    build: Callable[[], ScorelineTeamModel],
    season: str,
    dbsession: Session,
    gameweeks: Sequence[int],
    horizon: int = 1,
) -> ModelScore:
    """
    Score a team model on gameweeks it was not fitted to, one gameweek at a time.

    For each gameweek in `gameweeks`, fit a fresh model on everything before it
    and score the next `horizon` gameweeks. `build` is called once per gameweek
    because a model is fitted in place.
    """
    # deferred slow import
    from airsenal.prediction.team_models.fitting import (  # noqa: PLC0415
        get_fitted_team_model,
    )

    score = ModelScore()
    for gameweek in gameweeks:
        evaluation_gameweeks = list(range(gameweek, gameweek + horizon))
        fixtures = get_fixtures_for_gameweeks(
            evaluation_gameweeks, season=season, dbsession=dbsession
        )
        if not fixtures:
            logger.info("No fixtures for %s GW%s, skipping", season, gameweek)
            continue
        model = get_fitted_team_model(gameweek, season, dbsession, model=build())
        score += score_team_model(model, fixtures)
        logger.info(
            "GW%s: mean log probability %.4f over %s fixtures",
            gameweek,
            score.mean_log_probability,
            score.n_observations,
        )
    return score


def backtest_player_model(
    build: Callable[[], PlayerModel],
    season: str,
    dbsession: Session,
    gameweeks: Sequence[int],
    positions: Sequence[Position] | None = None,
    horizon: int = 1,
) -> ModelScore:
    """
    Score a player model on gameweeks it was not fitted to, one gameweek at a time.

    The equivalent of `backtest_team_model` for player models.

    Args:
        positions: Which positions to fit and score. Every position by default.
    """
    # deferred slow import
    from airsenal.prediction.player_models.fitting import (  # noqa: PLC0415
        fit_player_data,
    )

    positions = list(positions) if positions is not None else list(Position)
    score = ModelScore()
    for gameweek, _, player_scores in _windows_with_performances(
        horizon, gameweeks, season, dbsession
    ):
        probabilities = pd.concat(
            [
                fit_player_data(
                    position, gameweek, season, model=build(), dbsession=dbsession
                )
                for position in positions
            ]
        )
        score += score_player_model(probabilities, player_scores)
        logger.info(
            "GW%s: mean log probability %.4f over %s performances",
            gameweek,
            score.mean_log_probability,
            score.n_observations,
        )
    return score


def backtest_points(
    build: Callable[[], PointsModel] | None = None,
    *,
    season: str,
    dbsession: Session,
    gameweeks: Sequence[int],
    horizon: int = 1,
) -> PointsScore:
    """
    Score predicted points on gameweeks the models were not fitted to.

    For each gameweek in `gameweeks`, fit fresh models on everything before it,
    predict the next `horizon` gameweeks, and score those predictions against
    what the players actually scored. This tests the whole points calculation rather
    than one model in isolation, so use it to check whether a change to any part of
    it is an improvement.

    Unlike `backtest_team_model` and `backtest_player_model`, this writes to the
    database: each gameweek's predictions are stored under their own tag, prefixed
    with `Backtest_<season>_GW<gameweek>_`.

    Args:
        build: Called once per gameweek, because a model is fitted in place. The
            package default points model when None.
    """
    # deferred slow import
    from airsenal.prediction.run import make_predictedscore_table  # noqa: PLC0415

    score = PointsScore()
    for gameweek, evaluation_gameweeks, player_scores in _windows_with_performances(
        horizon, gameweeks, season, dbsession
    ):
        tag = make_predictedscore_table(
            gameweeks=evaluation_gameweeks,
            season=season,
            tag_prefix=f"Backtest_{season}_GW{gameweek}_",
            points_model=build() if build is not None else None,
            dbsession=dbsession,
        )
        predictions = get_predictions_for_gameweeks(
            evaluation_gameweeks, tag, season=season, dbsession=dbsession
        )
        score += score_points_predictions(predictions, player_scores)
        logger.info(
            "GW%s: mean absolute error %.4f over %s performances",
            gameweek,
            score.mean_absolute_error,
            score.n_observations,
        )
    return score


def score_minutes_model(
    model: MinutesModel,
    player_scores: Iterable[PlayerScore],
    n_gameweeks: int = 1,
    *,
    season: str,
    dbsession: Session,
) -> MinutesScore:
    """
    How well `model` predicted the minutes in `player_scores`.

    Each performance is predicted from its own gameweek, so the model never
    sees the match it is being scored on.

    Args:
        n_gameweeks: How many gameweeks to say are being predicted, which models may
            use to decide how many recent appearances to look at.
    """
    total = MinutesScore()
    for score in player_scores:
        gameweek = score.fixture.gameweek
        if gameweek is None:
            total += MinutesScore(n_skipped=1)
            continue
        distribution = model.predict(
            MinutesRequest(
                player=score.player,
                root_gameweek=gameweek,
                fixture_gameweek=gameweek,
                season=season,
                n_gameweeks=n_gameweeks,
                dbsession=dbsession,
            )
        )
        actual = float(score.minutes)
        band = minutes_band(actual)
        low, high = MINUTES_BANDS[band]
        probability = distribution.probability_between(low, high)
        total += MinutesScore(
            total_absolute_error=abs(distribution.expected_minutes - actual),
            n_observations=1,
            n_correct_band=int(minutes_band(distribution.expected_minutes) == band),
            total_log_probability=_log(probability),
            n_impossible=int(probability == 0.0),
        )
    return total


def backtest_minutes_model(
    build: Callable[[], MinutesModel],
    season: str,
    dbsession: Session,
    gameweeks: Sequence[int],
    horizon: int = 1,
) -> MinutesScore:
    """
    Score a minutes model over `gameweeks`, one gameweek at a time.

    The equivalent of `backtest_team_model` for minutes models. They are not fitted,
    so `build` is only called once per gameweek for consistency.
    """
    score = MinutesScore()
    for gameweek, _, player_scores in _windows_with_performances(
        horizon, gameweeks, season, dbsession
    ):
        score += score_minutes_model(
            build(),
            player_scores,
            horizon,
            season=season,
            dbsession=dbsession,
        )
        logger.info(
            "GW%s: mean absolute error %.2f minutes, band accuracy %.3f over %s "
            "performances (%.1f%% given no chance at all)",
            gameweek,
            score.mean_absolute_error,
            score.band_accuracy,
            score.n_observations,
            100 * score.impossible_fraction,
        )
    return score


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


def score_prediction_breakdown(
    model: PointsModel,
    player_scores: Iterable[PlayerScore],
    *,
    root_gameweek: int,
    season: str,
    dbsession: Session,
) -> BreakdownScore:
    """
    Score a fitted points model on every part of its predictions that it reports.

    This shows which part of a prediction was wrong, e.g. the minutes or the goals.
    The optional parts of a `PointsPrediction` are only scored if they are present.

    The minutes score is the error in the model's expected minutes. Use
    `score_minutes_model` to evaluate a minutes model's full distribution.

    Args:
        model: Already fitted, for a window with `root_gameweek` as its first
            gameweek.
        player_scores: The performances to score against, all within that
            window.
    """
    total = BreakdownScore()
    predicted_points: list[float] = []
    actual_points: list[float] = []
    for score in player_scores:
        position = score.player.position(season)
        if score.fixture.gameweek is None or position is None:
            total += BreakdownScore(points=PointsScore(n_skipped=1))
            continue
        prediction = model.predict(
            PointsRequest(
                player=score.player,
                fixture=score.fixture,
                root_gameweek=root_gameweek,
                season=season,
                dbsession=dbsession,
            )
        )
        predicted_points.append(prediction.expected_points)
        actual_points.append(float(score.points))
        total += _score_one(prediction, score, position)

    # The rank correlation needs all the performances at once, so unlike the errors it
    # can't be accumulated one at a time.
    correlation = _rank_correlation(
        np.asarray(predicted_points, dtype=float),
        np.asarray(actual_points, dtype=float),
    )
    if correlation is None:
        return total
    return total + BreakdownScore(
        points=PointsScore(total_rank_correlation=correlation, n_ranked=1)
    )


def _score_one(
    prediction: PointsPrediction, score: PlayerScore, position: str
) -> BreakdownScore:
    """One prediction against one performance, part by part."""
    error = abs(prediction.expected_points - float(score.points))
    played = int(score.minutes) > 0
    points = PointsScore(
        total_absolute_error=error,
        total_squared_error=error**2,
        n_observations=1,
        total_absolute_error_played=error if played else 0.0,
        n_played=int(played),
    )

    minutes = None
    if prediction.expected_minutes is not None:
        minutes = ErrorScore(
            total_absolute_error=abs(
                prediction.expected_minutes - float(score.minutes)
            ),
            n_observations=1,
        )

    involvement = None
    if prediction.involvement is not None:
        involvement = involvement_error(
            prediction.involvement.prob_score,
            prediction.involvement.prob_assist,
            score,
        )

    components = None
    if prediction.components is not None:
        actual = actual_component_points(score, position)
        components = {
            name: ErrorScore(
                total_absolute_error=abs(expected - actual[name]), n_observations=1
            )
            for name, expected in prediction.components.items()
            if name in actual
        }
    return BreakdownScore(
        points=points,
        minutes=minutes,
        involvement=involvement,
        components=components,
    )


def backtest_breakdown(
    build: Callable[[], PointsModel] | None = None,
    *,
    season: str,
    dbsession: Session,
    gameweeks: Sequence[int],
    horizon: int = 1,
) -> BreakdownScore:
    """
    Score every part of a points model on gameweeks it was not fitted to.

    Like `backtest_points`, but scores each part of the predictions as well as the
    total, and does not write anything to the database.

    Args:
        build: Called once per gameweek, because a model is fitted in place. The
            package default points model when None.
    """
    # deferred slow import
    from airsenal.prediction.points_models import build_points_model  # noqa: PLC0415

    total = BreakdownScore()
    for gameweek, evaluation_gameweeks, player_scores in _windows_with_performances(
        horizon, gameweeks, season, dbsession
    ):
        model = build() if build is not None else build_points_model()
        model = model.fit(
            PointsFitRequest(
                gameweeks=evaluation_gameweeks, season=season, dbsession=dbsession
            )
        )
        total += score_prediction_breakdown(
            model,
            player_scores,
            root_gameweek=gameweek,
            season=season,
            dbsession=dbsession,
        )
        logger.info(
            "GW%s: mean absolute error %.4f points over %s performances",
            gameweek,
            total.points.mean_absolute_error,
            total.points.n_observations,
        )
    return total
