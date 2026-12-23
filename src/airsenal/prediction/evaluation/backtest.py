"""Scoring models on gameweeks they were not fitted to."""

from collections.abc import Callable, Iterator, Sequence

import pandas as pd
from sqlalchemy.orm.session import Session

from airsenal.core.logging import get_logger
from airsenal.db.models import PlayerScore
from airsenal.db.queries.fixtures import get_fixtures_for_gameweeks
from airsenal.db.queries.predictions import get_predictions_for_gameweeks
from airsenal.db.queries.scores import get_player_scores_for_gameweeks
from airsenal.game.enums import Position
from airsenal.prediction.evaluation.scores import (
    BreakdownScore,
    MinutesScore,
    ModelScore,
    PointsScore,
)
from airsenal.prediction.evaluation.scoring import (
    score_minutes_model,
    score_player_model,
    score_points_predictions,
    score_prediction_breakdown,
    score_team_model,
)
from airsenal.prediction.protocols import (
    MinutesModel,
    PlayerModel,
    PointsFitRequest,
    PointsModel,
    ScorelineTeamModel,
)

logger = get_logger(__name__)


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
    from airsenal.prediction.predict import predict_points  # noqa: PLC0415

    score = PointsScore()
    for gameweek, evaluation_gameweeks, player_scores in _windows_with_performances(
        horizon, gameweeks, season, dbsession
    ):
        tag = predict_points(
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
