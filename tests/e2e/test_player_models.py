"""
Quick tests for every player model, using the small test database.

These run for every model in `PLAYER_MODELS`, so new models are tested automatically.
"""

import numpy as np
import pandas as pd
import pytest

from airsenal.game.enums import Position
from airsenal.prediction.player_models import (
    PLAYER_MODELS,
    ConjugatePlayerModel,
    build_player_model,
)
from airsenal.prediction.player_models.fitting import (
    fit_player_data,
    get_all_fitted_player_data,
)
from tests.e2e.conftest import (
    GAMEWEEKS_PER_PAST_SEASON,
    PAST_SEASONS,
    build_player_model_for_test,
)

FIT_SEASON = PAST_SEASONS[-1]
FIT_GAMEWEEK = GAMEWEEKS_PER_PAST_SEASON
PROBABILITY_COLUMNS = ["prob_score", "prob_assist", "prob_neither"]


@pytest.fixture(scope="module", params=sorted(PLAYER_MODELS))
def fitted(request, pipeline_db):
    model = build_player_model_for_test(request.param)
    return request.param, fit_player_data(
        Position.FWD, FIT_GAMEWEEK, FIT_SEASON, model=model, dbsession=pipeline_db
    )


def test_model_fits(fitted):
    _name, df = fitted
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0


def test_every_player_gets_all_three_probabilities(fitted):
    _name, df = fitted
    assert set(df.columns) >= set(PROBABILITY_COLUMNS)
    assert df[PROBABILITY_COLUMNS].notna().all().all()


def test_the_three_outcomes_partition_a_goal(fitted):
    """Each player's score, assist and neither probabilities sum to one."""
    _name, df = fitted
    assert np.allclose(df[PROBABILITY_COLUMNS].sum(axis=1), 1.0, atol=1e-5)
    assert (df[PROBABILITY_COLUMNS] >= 0).all().all()


@pytest.mark.parametrize("name", sorted(PLAYER_MODELS))
def test_every_position_is_fitted(pipeline_db, name):
    """The pipeline uses `get_all_fitted_player_data` to fit all the positions."""
    data = get_all_fitted_player_data(
        FIT_GAMEWEEK,
        FIT_SEASON,
        model=build_player_model_for_test(name),
        dbsession=pipeline_db,
    )
    assert set(data) == {str(p) for p in Position}
    for position, df in data.items():
        assert len(df) > 0, f"no players fitted for {position}"


def test_fitting_without_naming_a_model_uses_the_default_one(pipeline_db):
    """
    The default is the same model as in a normal run.

    The conjugate model is also fitted, to check that it gives different results.
    """
    default = fit_player_data(
        Position.FWD, FIT_GAMEWEEK, FIT_SEASON, dbsession=pipeline_db
    )
    named = fit_player_data(
        Position.FWD,
        FIT_GAMEWEEK,
        FIT_SEASON,
        model=build_player_model(),
        dbsession=pipeline_db,
    )
    conjugate = fit_player_data(
        Position.FWD,
        FIT_GAMEWEEK,
        FIT_SEASON,
        model=ConjugatePlayerModel(),
        dbsession=pipeline_db,
    )
    assert np.allclose(default[PROBABILITY_COLUMNS], named[PROBABILITY_COLUMNS])
    assert not np.allclose(default[PROBABILITY_COLUMNS], conjugate[PROBABILITY_COLUMNS])
