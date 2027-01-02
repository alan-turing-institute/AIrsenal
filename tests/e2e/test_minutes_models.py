"""
Tests for every minutes model, using the small test database.

These run for every model in `MINUTES_MODELS`, so new models are tested automatically.
"""

import math

import pytest
from sqlalchemy import select

from airsenal.db.models import Player, PlayerScore
from airsenal.db.queries.scores import get_player_scores_for_gameweeks
from airsenal.prediction.evaluation import (
    MinutesScore,
    backtest_minutes_model,
    score_minutes_model,
)
from airsenal.prediction.minutes_models import MINUTES_MODELS
from airsenal.prediction.protocols import MinutesRequest
from tests.e2e.conftest import PAST_SEASONS

SEASON = PAST_SEASONS[-1]
PREDICT_FROM = 6
SCORE_GAMEWEEKS = [7, 8]


@pytest.mark.parametrize("name", sorted(MINUTES_MODELS))
def test_every_minutes_model_predicts_valid_distribution(pipeline_db, name):
    model = MINUTES_MODELS[name]().fit(PREDICT_FROM, SEASON, pipeline_db)
    player = pipeline_db.scalars(select(Player)).first()
    distribution = model.predict(
        MinutesRequest(
            player=player,
            root_gameweek=PREDICT_FROM,
            fixture_gameweek=PREDICT_FROM,
            season=SEASON,
            n_gameweeks=len(SCORE_GAMEWEEKS),
            dbsession=pipeline_db,
        )
    )
    assert distribution.minutes
    assert sum(distribution.weights) == pytest.approx(1.0)
    # everyone plays 45 or 90 minutes in every fixture in the test database
    assert 0.0 <= distribution.expected_minutes <= 90.0


@pytest.mark.parametrize("name", sorted(MINUTES_MODELS))
def test_every_minutes_model_can_be_scored(pipeline_db, name):
    player_scores = get_player_scores_for_gameweeks(
        SCORE_GAMEWEEKS, SEASON, dbsession=pipeline_db
    )
    score = score_minutes_model(
        MINUTES_MODELS[name]().fit(SCORE_GAMEWEEKS[0], SEASON, pipeline_db),
        player_scores,
        season=SEASON,
        dbsession=pipeline_db,
    )
    assert score.n_observations == len(player_scores)
    assert math.isfinite(score.mean_absolute_error)
    assert 0.0 <= score.band_accuracy <= 1.0
    assert 0.0 <= score.impossible_fraction <= 1.0
    assert 0.0 <= score.brier_score <= 2.0
    assert score.root_mean_squared_error >= score.mean_absolute_error
    # a log probability is never positive
    assert score.mean_log_probability <= 0


@pytest.mark.parametrize("name", sorted(MINUTES_MODELS))
def test_backtest_minutes_model(pipeline_db, name):
    score = backtest_minutes_model(
        MINUTES_MODELS[name],
        season=SEASON,
        dbsession=pipeline_db,
        gameweeks=SCORE_GAMEWEEKS,
    )
    assert score.n_observations > 0
    assert math.isfinite(score.mean_absolute_error)


def test_backtest_predicts_from_first_gameweek_of_window(pipeline_db):
    """As when predicting several gameweeks for real."""
    roots = []

    class Model(MINUTES_MODELS["recent"]):
        def predict(self, request):
            roots.append((request.root_gameweek, request.fixture_gameweek))
            return super().predict(request)

    backtest_minutes_model(
        Model, season=SEASON, dbsession=pipeline_db, gameweeks=[6], horizon=2
    )
    assert set(roots) == {(6, 6), (6, 7)}


def test_perfect_score_if_minutes_never_change(pipeline_db):
    """
    Some players always play the same minutes, so the score should be perfect.

    If this fails, the model is not using the player's past appearances.
    """
    always_90 = pipeline_db.scalars(
        select(Player).where(Player.player_id % 5 != 0)
    ).first()
    scores = [
        score
        for score in get_player_scores_for_gameweeks(
            SCORE_GAMEWEEKS, SEASON, dbsession=pipeline_db
        )
        if score.player_id == always_90.player_id
    ]
    assert scores, "expected the chosen player to have played"
    assert all(score.minutes == 90 for score in scores)
    score = score_minutes_model(
        MINUTES_MODELS["recent"](), scores, season=SEASON, dbsession=pipeline_db
    )
    assert score.mean_absolute_error == pytest.approx(0.0)
    assert score.band_accuracy == 1.0


def test_empty_score_is_zero():
    empty = MinutesScore()
    assert empty.mean_absolute_error == 0.0
    assert empty.band_accuracy == 0.0
    assert empty.mean_log_probability == 0.0
    assert empty.impossible_fraction == 0.0


def test_impossible_fraction_counts_zero_probability_outcomes(pipeline_db):
    """
    Count how often the model gave no chance to the minutes a player actually got.

    Players in the test database always play 45 or 90 minutes, so the model says they
    will never be benched. The log score alone wouldn't show why it was so bad.
    """
    score = pipeline_db.scalars(select(PlayerScore)).first()
    original = score.minutes
    score.minutes = 0
    try:
        result = score_minutes_model(
            MINUTES_MODELS["recent"](),
            [score],
            season=SEASON,
            dbsession=pipeline_db,
        )
    finally:
        score.minutes = original
    assert result.n_observations == 1
    assert result.n_impossible == 1
    assert result.impossible_fraction == 1.0


def test_fixtures_without_gameweek_are_skipped(pipeline_db):
    """Fixtures with no gameweek can't be predicted."""
    score = pipeline_db.scalars(select(PlayerScore)).first()
    original = score.fixture.gameweek
    score.fixture.gameweek = None
    try:
        result = score_minutes_model(
            MINUTES_MODELS["recent"](),
            [score],
            season=SEASON,
            dbsession=pipeline_db,
        )
    finally:
        score.fixture.gameweek = original
    assert result.n_observations == 0
    assert result.n_skipped == 1
