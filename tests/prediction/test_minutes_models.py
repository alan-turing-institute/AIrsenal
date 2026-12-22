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
    build_minutes_model,
)
from airsenal.prediction.protocols import MinutesDistribution, MinutesRequest


def test_a_uniform_distribution_weights_every_value_equally():
    distribution = MinutesDistribution.uniform([90.0, 45.0, 0.0])
    assert distribution.weights == (1 / 3, 1 / 3, 1 / 3)
    assert distribution.expected_minutes == pytest.approx(45.0)


def test_the_expectation_is_the_weighted_average():
    """This is how expected points are calculated from a distribution."""
    distribution = MinutesDistribution(minutes=(0.0, 90.0), weights=(0.25, 0.75))
    assert distribution.expectation(lambda minutes: minutes) == pytest.approx(67.5)
    # expected points, with two points for playing 60 minutes
    assert distribution.expectation(
        lambda minutes: 2.0 if minutes >= 60 else 0.0
    ) == pytest.approx(1.5)


def test_a_uniform_expectation_is_the_average_over_recent_minutes():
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
def test_an_impossible_distribution_is_refused(minutes, weights):
    """
    Creating an invalid distribution is an error.

    The distribution checks this itself, so it applies to every model.
    """
    with pytest.raises(ValueError, match=r"minutes|weight|one"):
        MinutesDistribution(minutes=minutes, weights=weights)


def test_probability_between_reads_the_weight_in_a_band():
    distribution = MinutesDistribution(
        minutes=(0.0, 30.0, 90.0), weights=(0.5, 0.2, 0.3)
    )
    assert distribution.probability_between(0.0, 1.0) == pytest.approx(0.5)
    assert distribution.probability_between(1.0, 60.0) == pytest.approx(0.2)
    assert distribution.probability_between(60.0, math.inf) == pytest.approx(0.3)


@pytest.mark.parametrize(
    ("minutes", "band"), [(0.0, 0), (1.0, 1), (59.0, 1), (60.0, 2), (90.0, 2)]
)
def test_the_bands_are_the_ones_the_scoring_rules_use(minutes, band):
    """No points for not playing, one for playing, and two for 60 minutes or more."""
    assert minutes_band(minutes) == band


def test_the_bands_cover_every_possible_number_of_minutes():
    assert MINUTES_BANDS[0][0] == 0.0
    assert MINUTES_BANDS[-1][1] == math.inf
    for (_, high), (low, _) in pairwise(MINUTES_BANDS):
        assert high == low


def test_the_table_builds_the_default_model():
    assert isinstance(build_minutes_model(), RecentMinutesModel)
    assert set(MINUTES_MODELS) == {"recent"}


def test_the_lookback_is_the_models_own_business():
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


def test_a_player_who_is_not_available_plays_no_minutes():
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
