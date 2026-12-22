"""
Tests for fitting player models, and scaling goals by minutes.

These check the calculations for scaling and the conjugate model, with one `slow` test
using two seasons of real data. tests/e2e/test_player_models.py fits every model using a
small database.
"""

import numpy as np
import pandas as pd
import pytest

from airsenal.prediction.player_models import (
    ConjugatePlayerConfig,
    ConjugatePlayerModel,
    NumpyroPlayerModel,
)
from airsenal.prediction.player_models.fitting import fit_player_data
from airsenal.prediction.player_models.scaling import scale_goals_by_minutes
from tests.conftest import past_data_session_scope


def test_scale_goals_by_minutes():
    """
    Scaling goal involvements by minutes played reduces the "neither" count.

    It is reduced by the fraction of minutes the player was not on the pitch.
    """
    goals = np.zeros((2, 2, 3))
    goals[0, :, :] = np.array([[0, 0, 0], [1, 2, 3]])
    goals[1, :, :] = np.array([[0, 1, 2], [1, 0, 2]])
    minutes = np.array([[90, 90], [45, 45]])
    scaled_goals = scale_goals_by_minutes(goals, minutes)
    assert (scaled_goals == np.array([[1, 2, 3], [1, 1, 1]])).all()


def test_scale_goals_by_minutes_player_with_no_team_goals():
    """
    A player who was never on the pitch for a goal has zero for all their counts.

    This checks that we don't divide by zero matches when calculating their average.
    """
    goals = np.zeros((2, 2, 3))
    goals[0, :, :] = np.array([[1, 0, 0], [0, 1, 0]])  # involved in two goals
    goals[1, :, :] = np.array([[0, 0, 0], [0, 0, 0]])  # never on for one
    minutes = np.array([[90, 90], [90, 90]])

    scaled_goals = scale_goals_by_minutes(goals, minutes)

    assert (scaled_goals[1] == np.array([0, 0, 0])).all()
    assert scaled_goals[0].sum() > 0


def test_get_conjugate_prior():
    pm = ConjugatePlayerModel(ConjugatePlayerConfig(n_goals_prior=0, epsilon=None))
    goals = np.zeros((2, 2, 3))
    goals[0, :, :] = np.array([[0, 0, 0], [2, 2, 5]])
    goals[1, :, :] = np.array([[0, 1, 2], [1, 0, 2]])

    minutes = np.array([[90, 90], [90, 90]])
    scaled_goals = scale_goals_by_minutes(goals, minutes)
    assert (pm.get_prior(scaled_goals, n_goals_prior=15) == np.array([3, 3, 9])).all()

    minutes = np.array([[90, 90], [45, 45]])
    scaled_goals = scale_goals_by_minutes(goals, minutes)
    assert (pm.get_prior(scaled_goals, n_goals_prior=4) == np.array([1, 1, 2])).all()


def test_fit_conjugate_player_model():
    """Fitting ConjugatePlayerModel gives the expected posterior."""
    pm = ConjugatePlayerModel(ConjugatePlayerConfig(n_goals_prior=0, epsilon=None))
    y = np.zeros((2, 2, 3))
    y[0, :, :] = np.array([[0, 0, 0], [1, 2, 3]])  # all y add to 4
    y[1, :, :] = np.array([[1, 2, 1], [2, 0, 0]])
    data = {
        "y": y,
        "player_ids": [0, 1],
        "minutes": 90 * np.ones((2, 2)),
    }

    pm = pm.fit(data)
    assert (pm.posterior == np.array([[1, 2, 3], [3, 2, 1]])).all()

    # The prior is set when creating the model, so changing it needs a new one.
    pm = ConjugatePlayerModel(ConjugatePlayerConfig(n_goals_prior=3, epsilon=None))
    pm = pm.fit(data)
    assert (pm.posterior == np.array([[2, 3, 4], [4, 3, 2]])).all()


@pytest.mark.slow
@pytest.mark.parametrize("model", [NumpyroPlayerModel(), ConjugatePlayerModel()])
def test_get_fitted_player_model(model):
    """
    Fit a player model against two full seasons.

    This checks that it works with real data, and is `slow` so has its own CI step.
    tests/e2e/test_player_models.py has more checks of every model, with a small
    database.
    """
    with past_data_session_scope() as ts:
        fitted = fit_player_data("FWD", 12, "1819", model=model, dbsession=ts)
        assert isinstance(fitted, pd.DataFrame)
        assert len(fitted) > 0
        # The three probabilities must add up to one for every player. Also check that
        # there are some players, as a model could fit without returning any.
        probabilities = fitted[["prob_score", "prob_assist", "prob_neither"]]
        assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
        assert (probabilities >= 0).all().all()
