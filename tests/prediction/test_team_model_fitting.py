"""
Tests for fitting team models, and creating the data to fit them.

tests/e2e/test_team_models.py fits every model using a small database.
"""

import pytest
from bpl import ExtendedDixonColesMatchPredictor, NeutralDixonColesMatchPredictor

from airsenal.prediction.team_models.dixon_coles import (
    DEFAULT_TEAM_EPSILON,
    DixonColesTeamModel,
)
from airsenal.prediction.team_models.fitting import (
    get_fitted_team_model,
    get_ratings_dict,
    get_result_dict,
)
from tests.conftest import past_data_session_scope


def test_get_result_dict():
    with past_data_session_scope() as ts:
        d = get_result_dict(10, "1819", ts)
        assert isinstance(d, dict)
        assert len(d) > 0


def test_get_ratings_dict():
    with past_data_session_scope() as ts:
        rd = get_result_dict(10, "1819", ts)
        teams = set(rd["home_team"]) | set(rd["away_team"])
        d = get_ratings_dict("1819", teams, ts)
        assert isinstance(d, dict)
        assert len(d) >= 20


@pytest.mark.slow
def test_get_fitted_team_model():
    """
    Fit the goals-based team models against two full seasons.

    This checks that they work with real data, and is `slow` so has its own CI step.
    tests/e2e/test_team_models.py has more checks, with a small database.

    The default model can't be used here, as the database has seasons 1718 and 1819 and
    the FPL API has only had expected goals since 2223.
    """
    # extended model with the default epsilon
    with past_data_session_scope() as ts:
        model_team = get_fitted_team_model(10, "1819", ts, model=DixonColesTeamModel())
        assert isinstance(model_team.model, ExtendedDixonColesMatchPredictor)
        assert model_team.epsilon == DEFAULT_TEAM_EPSILON
    # extended model with epsilon = 0.5
    with past_data_session_scope() as ts:
        model_team = get_fitted_team_model(
            10, "1819", ts, model=DixonColesTeamModel(epsilon=0.5)
        )
        assert isinstance(model_team.model, ExtendedDixonColesMatchPredictor)
        assert model_team.epsilon == 0.5
    # neutral model with epsilon = 0.5
    with past_data_session_scope() as ts:
        model_team = get_fitted_team_model(
            10, "1819", ts, model=DixonColesTeamModel(neutral=True, epsilon=0.5)
        )
        assert isinstance(model_team.model, NeutralDixonColesMatchPredictor)
        assert model_team.epsilon == 0.5
    # neutral model with no epsilon passed
    with past_data_session_scope() as ts:
        model_team = get_fitted_team_model(
            10, "1819", ts, model=DixonColesTeamModel(neutral=True)
        )
        assert isinstance(model_team.model, NeutralDixonColesMatchPredictor)
        assert model_team.epsilon == DEFAULT_TEAM_EPSILON


def test_the_default_model_needs_a_season_with_expected_goals():
    """
    The default model can't be fitted to seasons without expected goals.

    There are none before 2223, so backtests and replays of earlier seasons need to use
    a model fitted to goals. This is fast as the error is before any fitting.
    """
    with past_data_session_scope() as ts, pytest.raises(ValueError, match="No match"):
        get_fitted_team_model(10, "1819", ts)
