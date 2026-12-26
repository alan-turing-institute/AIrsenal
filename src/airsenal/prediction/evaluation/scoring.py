"""Scoring predictions, or a model that has been fitted, against what happened."""

from collections.abc import Iterable, Sequence
from math import lgamma

import numpy as np
import pandas as pd
from sqlalchemy.orm.session import Session

from airsenal.db.models import Fixture, PlayerPrediction, PlayerScore
from airsenal.game.scoring import MAX_GOALS, MIN_MINUTES_FULL
from airsenal.prediction.evaluation.scores import (
    BreakdownScore,
    ErrorScore,
    InvolvementScore,
    MinutesScore,
    ModelScore,
    PointsScore,
)
from airsenal.prediction.point_components import actual_component_points
from airsenal.prediction.protocols import (
    MinutesModel,
    MinutesRequest,
    PointsModel,
    PointsPrediction,
    PointsRequest,
    ScorelineTeamModel,
)

# The minimum probability used in log scores. Without it, any model that gives zero
# probability to something that happened would score minus infinity, and such models
# could not be compared.
MIN_PROBABILITY = 1e-12

# The minimum number of observations needed to calculate a rank correlation. With only
# two, the ranking is either completely right or completely wrong.
MIN_RANKED = 3

# The groups of minutes a minutes model is scored on. FPL gives no points for not
# playing, one for playing, and two (plus any clean sheet points) from
# `MIN_MINUTES_FULL`. Playing at least `KEY_PLAYER_MINUTES` doesn't give any more, but
# suggests a player is important to their team.
KEY_PLAYER_MINUTES = 80
MINUTES_BANDS = (
    (0.0, 1.0),
    (1.0, float(MIN_MINUTES_FULL)),
    (float(MIN_MINUTES_FULL), float(KEY_PLAYER_MINUTES)),
    (float(KEY_PLAYER_MINUTES), float("inf")),
)


def _log(probability: float) -> float:
    return float(np.log(max(probability, MIN_PROBABILITY)))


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


def score_minutes_model(
    model: MinutesModel,
    player_scores: Iterable[PlayerScore],
    n_gameweeks: int = 1,
    *,
    root_gameweek: int | None = None,
    season: str,
    dbsession: Session,
) -> MinutesScore:
    """
    How well a fitted `model` predicted the minutes in `player_scores`.

    Args:
        n_gameweeks: How many gameweeks to say are being predicted, which models may
            use to decide how many recent appearances to look at.
        root_gameweek: The gameweek to predict from. If None, each performance is
            predicted from its own gameweek.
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
                root_gameweek=gameweek if root_gameweek is None else root_gameweek,
                fixture_gameweek=gameweek,
                season=season,
                n_gameweeks=n_gameweeks,
                dbsession=dbsession,
            )
        )
        actual = float(score.minutes)
        band = minutes_band(actual)
        probabilities = [
            distribution.probability_between(low, high) for low, high in MINUTES_BANDS
        ]
        probability = probabilities[band]
        total += MinutesScore(
            total_absolute_error=abs(distribution.expected_minutes - actual),
            total_squared_error=(distribution.expected_minutes - actual) ** 2,
            total_brier_score=sum(
                (value - (i == band)) ** 2 for i, value in enumerate(probabilities)
            ),
            n_observations=1,
            n_correct_band=int(np.argmax(probabilities) == band),
            total_log_probability=_log(probability),
            n_impossible=int(probability == 0.0),
        )
    return total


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
