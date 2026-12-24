"""Tests that the gradients used to fit the weighted minutes model are correct."""

import numpy as np
import pytest
from scipy.optimize import approx_fprime

from airsenal.prediction.minutes_models.availability import availability_loss
from airsenal.prediction.minutes_models.usual_minutes import new_player_loss


def _check_gradient(loss, coefficients, *args):
    """Compare it to how much the loss changes after a small step."""
    _, gradient = loss(coefficients, *args)
    numerical = approx_fprime(coefficients, lambda c: loss(c, *args)[0])
    assert gradient == pytest.approx(numerical, abs=1e-4)


def test_availability_gradient():
    rng = np.random.default_rng(1)
    n_groups, n_terms = 20, 5
    _check_gradient(
        availability_loss,
        rng.normal(size=n_terms),
        rng.normal(size=(n_groups, n_terms)),
        rng.uniform(size=n_groups),
        rng.uniform(size=n_groups),
        rng.normal(size=n_terms),
        0.3,
    )


def test_availability_loss_is_the_weighted_log_loss():
    """As described in its comments, before it is simplified."""
    values = np.array([[1.0, 0.0], [1.0, 2.0]])
    shares, weights = np.array([0.8, 0.3]), np.array([1.0, 0.5])
    coefficients = np.array([0.4, -0.7])
    predicted = 1 / (1 + np.exp(-values @ coefficients))
    expected = -weights @ (
        shares * np.log(predicted) + (1 - shares) * np.log(1 - predicted)
    )
    loss, _ = availability_loss(
        coefficients, values, shares, weights, coefficients, penalty=1.0
    )
    assert loss == pytest.approx(expected)


def test_new_player_gradient():
    rng = np.random.default_rng(1)
    n_matches, n_bands, n_terms = 20, 4, 3
    _check_gradient(
        new_player_loss,
        rng.normal(size=n_bands * n_terms),
        rng.normal(size=(n_matches, n_terms)),
        np.eye(n_bands)[rng.integers(n_bands, size=n_matches)],
        0.3,
    )
