"""
Quick tests for every team model, using the small test database.

tests/prediction/test_team_model_fitting.py has similar tests that use two full seasons,
which are marked `slow` so aren't run by default. These only have eight teams and 64
matches.

They run for every model in `TEAM_MODELS`, so new models are tested automatically.
"""

import math

import numpy as np
import pytest
from sqlalchemy import select

from airsenal.db.models import PlayerPrediction
from airsenal.db.queries.fixtures import get_fixture_teams, get_fixtures_for_gameweeks
from airsenal.prediction.evaluation import score_team_model
from airsenal.prediction.player_models import build_player_model
from airsenal.prediction.points_models import ComponentPointsModel
from airsenal.prediction.run import make_predictedscore_table
from airsenal.prediction.team_models import TEAM_MODELS, build_team_model
from airsenal.prediction.team_models.fitting import get_fitted_team_model
from airsenal.prediction.team_models.scorelines import PoissonScorelines
from tests.e2e.conftest import FUTURE_GAMEWEEKS, PAST_SEASONS, SEASON, TEAMS

FIT_SEASON = PAST_SEASONS[-1]
FIT_GAMEWEEK = 8


# These return samples rather than probabilities, so they may not be between 0 and 1 or
# sum to one.
SAMPLED_MODELS = {"random"}


@pytest.fixture(scope="module", params=sorted(TEAM_MODELS))
def fitted(request, pipeline_db):
    model = build_team_model(request.param)
    return request.param, get_fitted_team_model(
        FIT_GAMEWEEK, FIT_SEASON, pipeline_db, model=model
    )


def test_model_fits(fitted):
    _name, model = fitted
    assert model is not None


def test_model_knows_every_team(fitted):
    _name, model = fitted
    assert set(model.teams) >= set(TEAMS)


def test_score_probabilities_are_usable(fitted):
    name, model = fitted
    probabilities = np.asarray(
        model.predict_score_n_proba(np.arange(4), TEAMS[0], TEAMS[1], home=True)
    )
    assert probabilities.shape == (4,)
    assert all(math.isfinite(float(p)) for p in probabilities)
    if name not in SAMPLED_MODELS:
        assert all(0.0 <= float(p) <= 1.0 for p in probabilities)


def _outcome_probabilities(model, dbsession):
    """Win, draw and loss probabilities for one gameweek of fixtures."""
    fixtures = get_fixture_teams(
        get_fixtures_for_gameweeks(
            [FUTURE_GAMEWEEKS[0]], season=PAST_SEASONS[-1], dbsession=dbsession
        )
    )
    home_teams, away_teams = zip(*fixtures, strict=True)
    return model.predict_outcome_proba(home_teams, away_teams)


# Every team model must have `predict_outcome_proba`, including the constant and random
# ones.
def test_outcome_probabilities_cover_every_fixture(fitted, pipeline_db):
    _name, model = fitted
    probabilities = _outcome_probabilities(model, pipeline_db)
    # four fixtures per gameweek in the test database
    assert set(probabilities) == {"home_win", "draw", "away_win"}
    assert all(len(p) == 4 for p in probabilities.values())


@pytest.mark.parametrize("name", ["constant", "random"])
def test_outcome_probabilities_sum_to_one(pipeline_db, name):
    """
    The win, draw and loss probabilities sum to one for these models.

    This is not the case for every team model.
    """
    model = get_fitted_team_model(
        FIT_GAMEWEEK, FIT_SEASON, pipeline_db, model=build_team_model(name)
    )
    probabilities = _outcome_probabilities(model, pipeline_db)
    totals = (
        probabilities["home_win"] + probabilities["draw"] + probabilities["away_win"]
    )
    assert np.allclose(totals, 1.0)


# --- a model that predicts only a mean -----------------------------------------
#
# A model that predicts expected goals, but not the probability of each scoreline, can
# be an `ExpectedGoalsTeamModel` wrapped in `PoissonScorelines`. This is an example.


class AverageGoalsModel:
    """Every team scores the league average, with a flat home advantage."""

    def __init__(self, home_advantage: float = 0.2):
        self.home_advantage = home_advantage
        self.teams: list[str] | None = None
        self.rate = 0.0

    def fit(self, training_data):
        self.teams = sorted(
            {str(t) for t in training_data["home_team"]}
            | {str(t) for t in training_data["away_team"]}
        )
        goals = np.concatenate(
            [training_data["home_goals"], training_data["away_goals"]]
        )
        self.rate = float(np.mean(goals))
        return self

    def add_new_team(self, team_name, **kwargs):
        self.teams = sorted({*(self.teams or []), team_name})

    def predict_expected_goals(self, team, opponent, home=True, **kwargs):  # noqa: ARG002
        return self.rate + (self.home_advantage if home else 0.0)


def _wrapped_average_goals():
    """The model with `PoissonScorelines`, as it would be in `TEAM_MODELS`."""
    return PoissonScorelines(AverageGoalsModel())


def test_a_mean_only_model_can_be_fitted(pipeline_db):
    """The wrapped model works with `get_fitted_team_model`."""
    model = get_fitted_team_model(
        FIT_GAMEWEEK, FIT_SEASON, pipeline_db, model=_wrapped_average_goals()
    )
    assert set(model.teams) >= set(TEAMS)
    assert model.predict_expected_goals(TEAMS[0], TEAMS[1]) > 0


def test_a_mean_only_model_reaches_the_points_calculation(pipeline_db):
    """
    A model with only `predict_expected_goals` can be used to predict points.

    The points calculation doesn't need any changes to use it.
    """
    tag = make_predictedscore_table(
        gameweeks=FUTURE_GAMEWEEKS[:1],
        season=SEASON,
        points_model=ComponentPointsModel(
            team_model=_wrapped_average_goals(),
            player_model=build_player_model("constant"),
        ),
        dbsession=pipeline_db,
    )
    points = pipeline_db.scalars(
        select(PlayerPrediction.predicted_points).where(PlayerPrediction.tag == tag)
    ).all()
    assert points
    assert all(math.isfinite(p) for p in points)
    assert any(p > 0 for p in points)


def test_a_mean_only_model_can_be_scored(pipeline_db):
    """It is scored with the same function as the other team models."""
    model = get_fitted_team_model(
        FIT_GAMEWEEK, FIT_SEASON, pipeline_db, model=_wrapped_average_goals()
    )
    fixtures = get_fixtures_for_gameweeks(
        [FIT_GAMEWEEK], season=FIT_SEASON, dbsession=pipeline_db
    )
    score = score_team_model(model, fixtures)
    assert score.n_observations == len(fixtures)
    assert math.isfinite(score.total_log_probability)
