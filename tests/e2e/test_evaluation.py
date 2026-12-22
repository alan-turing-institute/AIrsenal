"""
Scoring models against actual results.

All the models should be scored in the same way, using the same matches, and better
models should get better scores. The constant models predict the same for every team or
player, so a real model should beat them.
"""

import math

import pytest
from sqlalchemy import select

from airsenal.db.models import PlayerPrediction, PlayerScore
from airsenal.db.queries.fixtures import get_fixtures_for_gameweeks
from airsenal.game.enums import Position
from airsenal.prediction.evaluation import (
    ModelScore,
    backtest_points,
    backtest_team_model,
    player_outcome_probability,
    score_player_model,
    score_team_model,
)
from airsenal.prediction.player_models import PLAYER_MODELS, build_player_model
from airsenal.prediction.player_models.fitting import fit_player_data
from airsenal.prediction.points_models import ComponentPointsModel
from airsenal.prediction.team_models import TEAM_MODELS, build_team_model
from airsenal.prediction.team_models.fitting import get_fitted_team_model
from tests.e2e.conftest import (
    FUTURE_GAMEWEEKS,
    PAST_SEASONS,
    build_player_model_for_test,
)
from tests.e2e.conftest import (
    SEASON as UNPLAYED_SEASON,
)

SEASON = PAST_SEASONS[-1]
FIT_GAMEWEEK = 6
SCORE_GAMEWEEKS = [7, 8]


def test_an_empty_score_is_a_number_not_a_crash():
    empty = ModelScore()
    assert empty.mean_log_probability == 0.0


def test_scores_add():
    total = ModelScore(-4.0, 2) + ModelScore(-6.0, 4, n_skipped=1)
    assert total == ModelScore(-10.0, 6, 1)
    assert total.mean_log_probability == pytest.approx(-10.0 / 6)


@pytest.mark.parametrize("name", sorted(TEAM_MODELS))
def test_every_team_model_can_be_scored(pipeline_db, name):
    """Every team model is scored with the same function."""
    model = get_fitted_team_model(
        FIT_GAMEWEEK, SEASON, pipeline_db, model=build_team_model(name)
    )
    fixtures = get_fixtures_for_gameweeks(
        SCORE_GAMEWEEKS, season=SEASON, dbsession=pipeline_db
    )
    score = score_team_model(model, fixtures)
    assert score.n_observations == len(fixtures)
    assert math.isfinite(score.total_log_probability)
    # a log probability is never positive
    assert score.total_log_probability <= 0


def test_a_fitted_model_beats_the_constant_one(pipeline_db):
    """
    A fitted model should beat one that predicts the same for every team.

    If it doesn't, there is something wrong with the score.
    """
    fixtures = get_fixtures_for_gameweeks(
        SCORE_GAMEWEEKS, season=SEASON, dbsession=pipeline_db
    )
    scores = {}
    for name in ("extended", "constant"):
        model = get_fitted_team_model(
            FIT_GAMEWEEK, SEASON, pipeline_db, model=build_team_model(name)
        )
        scores[name] = score_team_model(model, fixtures).mean_log_probability
    assert scores["extended"] > scores["constant"]


def test_fixtures_without_a_result_are_skipped_not_scored(pipeline_db):
    """Future gameweeks have no results to compare with."""
    model = get_fitted_team_model(
        FIT_GAMEWEEK, SEASON, pipeline_db, model=build_team_model("constant")
    )
    future = get_fixtures_for_gameweeks(
        FUTURE_GAMEWEEKS, season=UNPLAYED_SEASON, dbsession=pipeline_db
    )
    score = score_team_model(model, future)
    assert score.n_observations == 0
    assert score.n_skipped == len(future)


def test_backtest_walks_the_season_forward(pipeline_db):
    """A `TEAM_MODELS` entry can be used to create a new model for each gameweek."""
    score = backtest_team_model(
        TEAM_MODELS["constant"],
        season=SEASON,
        dbsession=pipeline_db,
        gameweeks=[6, 7, 8],
    )
    assert score.n_observations > 0
    assert math.isfinite(score.mean_log_probability)


@pytest.mark.parametrize("name", sorted(PLAYER_MODELS))
def test_every_player_model_can_be_scored(pipeline_db, name):
    probabilities = fit_player_data(
        Position.FWD,
        FIT_GAMEWEEK,
        SEASON,
        model=build_player_model_for_test(name),
        dbsession=pipeline_db,
    )
    player_scores = pipeline_db.scalars(select(PlayerScore)).all()
    score = score_player_model(probabilities, player_scores)
    assert score.n_observations > 0
    assert math.isfinite(score.total_log_probability)
    assert score.total_log_probability <= 0


def test_a_player_who_did_not_play_says_nothing_about_the_model():
    assert (
        player_outcome_probability(
            goals=0, assists=0, team_goals=2, minutes=0, probabilities=[0.1, 0.1, 0.8]
        )
        == 1.0
    )


def test_a_goalless_match_says_nothing_about_the_model():
    assert (
        player_outcome_probability(
            goals=0, assists=0, team_goals=0, minutes=90, probabilities=[0.1, 0.1, 0.8]
        )
        == 1.0
    )


def test_scoring_a_goal_is_likelier_for_a_better_scorer():
    """The score is better if the player more likely to score is the one who did."""
    likely = player_outcome_probability(
        goals=1, assists=0, team_goals=1, minutes=90, probabilities=[0.5, 0.1, 0.4]
    )
    unlikely = player_outcome_probability(
        goals=1, assists=0, team_goals=1, minutes=90, probabilities=[0.05, 0.1, 0.85]
    )
    assert likely > unlikely


def test_more_goals_than_the_team_scored_is_not_scored():
    """'neither' would be negative, which the model can't predict."""
    assert (
        player_outcome_probability(
            goals=2, assists=1, team_goals=1, minutes=90, probabilities=[0.3, 0.3, 0.4]
        )
        == 1.0
    )


def _constant_points_model():
    """A new points model that is quick to fit, using the constant models."""
    return ComponentPointsModel(
        team_model=build_team_model("constant"),
        player_model=build_player_model("constant"),
    )


def test_backtest_points_scores_the_whole_calculation(pipeline_db):
    """
    `backtest_points` scores the predicted points, rather than a single model.

    The models are fitted to matches before gameweek 7, and scored on gameweek 7.
    """
    score = backtest_points(
        _constant_points_model,
        season=SEASON,
        dbsession=pipeline_db,
        gameweeks=[7],
    )
    assert score.n_observations > 0
    assert math.isfinite(score.mean_absolute_error)
    assert math.isfinite(score.root_mean_squared_error)
    assert score.mean_absolute_error >= 0
    # every player in the test database played, so the whole gameweek is ranked and
    # both errors use the same players
    assert score.n_ranked == 1
    assert score.n_played == score.n_observations
    assert score.mean_absolute_error_played == pytest.approx(score.mean_absolute_error)


def test_a_backtest_leaves_its_predictions_behind_under_a_named_tag(pipeline_db):
    """Unlike the other backtests, this one saves its predictions to the database."""
    backtest_points(
        _constant_points_model,
        season=SEASON,
        dbsession=pipeline_db,
        gameweeks=[8],
    )
    tags = set(
        pipeline_db.scalars(
            select(PlayerPrediction.tag).where(
                PlayerPrediction.tag.like(f"Backtest_{SEASON}_GW8_%")
            )
        ).all()
    )
    assert len(tags) == 1
