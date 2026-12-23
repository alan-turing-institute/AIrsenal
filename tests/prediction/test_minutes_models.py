"""
Tests for the minutes distribution, and the default model based on recent minutes.

`tests/e2e/test_minutes_models.py` tests the models with a database.
"""

import math
from itertools import pairwise

import pytest

from airsenal.prediction.evaluation import MINUTES_BANDS, minutes_band
from airsenal.prediction.minutes_models import (
    MINUTES_MODELS,
    RecentMinutesConfig,
    RecentMinutesModel,
    WeightedMinutesModel,
    build_minutes_model,
)
from airsenal.prediction.protocols import MinutesDistribution, MinutesRequest


def test_uniform_distribution_has_equal_weights():
    distribution = MinutesDistribution.uniform([90.0, 45.0, 0.0])
    assert distribution.weights == (1 / 3, 1 / 3, 1 / 3)
    assert distribution.expected_minutes == pytest.approx(45.0)


def test_expectation_is_weighted_average():
    """This is how expected points are calculated from a distribution."""
    distribution = MinutesDistribution(minutes=(0.0, 90.0), weights=(0.25, 0.75))
    assert distribution.expectation(lambda minutes: minutes) == pytest.approx(67.5)
    # expected points, with two points for playing 60 minutes
    assert distribution.expectation(
        lambda minutes: 2.0 if minutes >= 60 else 0.0
    ) == pytest.approx(1.5)


def test_uniform_expectation_is_simple_average():
    """Uniform weights give a simple average over recent appearances."""
    recent = [90.0, 62.0, 13.0]
    distribution = MinutesDistribution.uniform(recent)

    def points(minutes: float) -> float:
        return 1.0 + (1.0 if minutes >= 60 else 0.0)

    assert distribution.expectation(points) == pytest.approx(
        sum(points(minutes) for minutes in recent) / len(recent)
    )


@pytest.mark.parametrize(
    ("minutes", "weights"),
    [
        ((), ()),
        ((90.0,), (0.5,)),
        ((90.0, 45.0), (1.0,)),
        ((-1.0,), (1.0,)),
        ((90.0, 45.0), (1.5, -0.5)),
    ],
)
def test_invalid_distribution_raises(minutes, weights):
    """
    Creating an invalid distribution is an error.

    The distribution checks this itself, so it applies to every model.
    """
    with pytest.raises(ValueError, match=r"minutes|weight|one"):
        MinutesDistribution(minutes=minutes, weights=weights)


def test_probability_between():
    distribution = MinutesDistribution(
        minutes=(0.0, 30.0, 90.0), weights=(0.5, 0.2, 0.3)
    )
    assert distribution.probability_between(0.0, 1.0) == pytest.approx(0.5)
    assert distribution.probability_between(1.0, 60.0) == pytest.approx(0.2)
    assert distribution.probability_between(60.0, math.inf) == pytest.approx(0.3)


@pytest.mark.parametrize(
    ("minutes", "band"),
    [(0.0, 0), (1.0, 1), (59.0, 1), (60.0, 2), (79.0, 2), (80.0, 3), (90.0, 3)],
)
def test_minutes_bands(minutes, band):
    """Zero, one and two appearance points, then those who play nearly all of it."""
    assert minutes_band(minutes) == band


def test_minutes_bands_have_no_gaps():
    assert MINUTES_BANDS[0][0] == 0.0
    assert MINUTES_BANDS[-1][1] == math.inf
    for (_, high), (low, _) in pairwise(MINUTES_BANDS):
        assert high == low


def test_default_minutes_model():
    assert isinstance(build_minutes_model(), WeightedMinutesModel)
    assert set(MINUTES_MODELS) == {"recent", "weighted"}


def test_number_of_recent_matches_is_set_in_config():
    """The number of matches to look back is set in the model's config."""
    assert RecentMinutesConfig().min_fixtures_behind == 3
    assert (
        RecentMinutesModel(
            RecentMinutesConfig(min_fixtures_behind=8)
        ).config.min_fixtures_behind
        == 8
    )


class AbsentPlayer:
    """A player who is injured or suspended."""

    player_id = 1

    def is_injured_or_suspended(self, season, root_gameweek, fixture_gameweek):  # noqa: ARG002
        return True


def test_unavailable_player_has_zero_minutes():
    """
    Injuries and suspensions are handled by the minutes model.

    So they are included when a minutes model is scored. Models can use `is_absent` to
    check for them.
    """
    distribution = RecentMinutesModel().predict(
        MinutesRequest(
            player=AbsentPlayer(),
            root_gameweek=5,
            fixture_gameweek=5,
            season="2526",
            n_gameweeks=1,
            dbsession=None,
        )
    )
    assert distribution.minutes == (0.0,)
    assert distribution.expected_minutes == 0.0
    # tests/e2e/test_point_components.py checks every component then gives no points
