"""
Tests for the wrappers that predict scorelines from a team's expected goals.

They allow models that only predict expected goals, like the xG model, to be used in
`TEAM_MODELS`. `PoissonScorelines` uses a Poisson distribution, and
`ConwayMaxwellScorelines` is similar but its spread can be changed.
`tests/e2e/test_team_models.py` tests fitting and predicting with a wrapped model.
"""

import math
from typing import Any

import numpy as np
import pytest
from scipy.stats import poisson

from airsenal.game.scoring import MAX_GOALS
from airsenal.prediction.protocols import TeamFitData
from airsenal.prediction.team_models.scorelines import (
    DEFAULT_GOAL_DISPERSION,
    POISSON_DISPERSION,
    ConwayMaxwellScorelines,
    PoissonScorelines,
    conway_maxwell_pmf,
    outcome_proba_from_scores,
)

TEAMS = ["AAA", "BBB"]


class FlatExpectedGoals:
    """A simple `ExpectedGoalsTeamModel` with the same rate for every team."""

    def __init__(self, rate: float = 1.4, home_advantage: float = 0.3):
        self.rate = rate
        self.home_advantage = home_advantage
        self.teams: list[str] | None = None
        self.fitted_with: TeamFitData | None = None

    def fit(self, training_data: TeamFitData) -> "FlatExpectedGoals":
        self.fitted_with = training_data
        self.teams = sorted(TEAMS)
        return self

    def add_new_team(self, team_name: str, **kwargs: Any) -> None:
        self.teams = sorted({*(self.teams or []), team_name})

    def predict_expected_goals(
        self,
        team: str,  # noqa: ARG002
        opponent: str,  # noqa: ARG002
        home: bool = True,
        **kwargs: Any,
    ) -> float:
        return self.rate + (self.home_advantage if home else 0.0)


@pytest.fixture
def wrapped():
    return PoissonScorelines(FlatExpectedGoals())


def test_the_distribution_sums_to_one(wrapped):
    """
    The probabilities add up to one, even though there is a maximum number of goals.

    The last value is the probability of that many goals or more, and is used by
    `score_team_model` for very high scores.
    """
    goals = np.arange(MAX_GOALS + 1)
    probabilities = wrapped.predict_score_n_proba(goals, TEAMS[0], TEAMS[1])
    assert probabilities.sum() == pytest.approx(1.0)
    assert all(0.0 <= float(p) <= 1.0 for p in probabilities)


def test_the_last_count_carries_the_tail(wrapped):
    """So very high scores are unlikely rather than impossible."""
    rate = wrapped.predict_expected_goals(TEAMS[0], TEAMS[1])
    last = wrapped.predict_score_n_proba(np.array([MAX_GOALS]), TEAMS[0], TEAMS[1])
    assert float(last[0]) > float(poisson.pmf(MAX_GOALS, rate))
    assert float(last[0]) == pytest.approx(float(poisson.sf(MAX_GOALS - 1, rate)))


def test_the_mean_survives_the_wrapping(wrapped):
    """The mean of the distribution is the model's expected goals."""
    goals = np.arange(MAX_GOALS + 1)
    probabilities = wrapped.predict_score_n_proba(goals, TEAMS[0], TEAMS[1])
    expected = float((goals * probabilities).sum())
    assert expected == pytest.approx(
        wrapped.predict_expected_goals(TEAMS[0], TEAMS[1]), rel=1e-3
    )


def test_negative_goal_counts_have_no_probability(wrapped):
    probabilities = wrapped.predict_score_n_proba(
        np.array([-1, 0, 1]), TEAMS[0], TEAMS[1]
    )
    assert float(probabilities[0]) == 0.0
    assert float(probabilities[1]) > 0.0


def test_home_advantage_reaches_the_distribution(wrapped):
    """The wrapper uses the model's prediction for the home and away teams."""
    at_home = wrapped.predict_score_n_proba(
        np.arange(MAX_GOALS + 1), TEAMS[0], TEAMS[1], home=True
    )
    away = wrapped.predict_score_n_proba(
        np.arange(MAX_GOALS + 1), TEAMS[0], TEAMS[1], home=False
    )
    goals = np.arange(MAX_GOALS + 1)
    assert float((goals * at_home).sum()) > float((goals * away).sum())


def test_fitting_and_new_teams_reach_the_wrapped_model(wrapped):
    """The wrapper uses the model for everything except scorelines."""
    training_data = {"home_team": np.array(TEAMS), "away_team": np.array(TEAMS[::-1])}
    assert wrapped.fit(training_data) is wrapped
    assert wrapped.model.fitted_with is training_data
    assert wrapped.teams == sorted(TEAMS)
    wrapped.add_new_team("CCC")
    assert "CCC" in wrapped.teams


def test_outcome_probabilities_are_derived_not_required(wrapped):
    """
    The wrapper calculates win, draw and loss probabilities from the scorelines.

    So every team model has `predict_outcome_proba`, and it is in the protocol.
    """
    outcomes = wrapped.predict_outcome_proba([TEAMS[0]], [TEAMS[1]])
    total = outcomes["home_win"][0] + outcomes["draw"][0] + outcomes["away_win"][0]
    assert total == pytest.approx(1.0, abs=1e-6)
    # the home team has an advantage
    assert outcomes["home_win"][0] > outcomes["away_win"][0]


def test_the_helper_and_the_method_agree(wrapped):
    direct = outcome_proba_from_scores(wrapped, [TEAMS[0]], [TEAMS[1]])
    through = wrapped.predict_outcome_proba([TEAMS[0]], [TEAMS[1]])
    for key in direct:
        assert math.isclose(float(direct[key][0]), float(through[key][0]))


class TestConwayMaxwellPmf:
    """
    The Conway-Maxwell distribution is like a Poisson, but its spread can be changed.

    We set its mean rather than its rate, so that changing the dispersion doesn't change
    the expected number of goals.
    """

    MEANS = np.array([0.4, 1.45, 2.9])

    @pytest.mark.parametrize("dispersion", [0.7, 1.0, 1.3, 2.0])
    def test_every_row_is_a_distribution(self, dispersion):
        pmf = conway_maxwell_pmf(self.MEANS, dispersion)
        assert pmf.shape == (len(self.MEANS), MAX_GOALS + 1)
        assert pmf.sum(axis=1) == pytest.approx(1.0)
        assert (pmf >= 0.0).all()

    @pytest.mark.parametrize("dispersion", [0.7, 1.0, 1.3, 2.0])
    def test_the_mean_is_the_mean_whatever_the_dispersion(self, dispersion):
        """The dispersion only changes the spread."""
        counts = np.arange(MAX_GOALS + 1)
        pmf = conway_maxwell_pmf(self.MEANS, dispersion)
        assert pmf @ counts == pytest.approx(self.MEANS)

    def test_a_dispersion_of_one_is_a_poisson(self):
        """
        It is the same as a Poisson if the dispersion is one.

        There is a small difference due to the maximum of ten goals, as this gives the
        Poisson a mean slightly below its rate. Here the rate is adjusted for that.
        """
        counts = np.arange(MAX_GOALS + 1)
        got = conway_maxwell_pmf(self.MEANS, POISSON_DISPERSION)
        want = poisson.pmf(counts[None, :], self.MEANS[:, None])
        want = want / want.sum(axis=1, keepdims=True)
        assert got == pytest.approx(want, abs=1e-3)

    def test_a_higher_dispersion_is_narrower(self):
        """The variance decreases as the dispersion increases."""
        counts = np.arange(MAX_GOALS + 1)
        mean = 1.45
        variances = [
            float(conway_maxwell_pmf(mean, dispersion)[0] @ (counts - mean) ** 2)
            for dispersion in (0.7, 1.0, 1.4, 2.0)
        ]
        assert variances == sorted(variances, reverse=True)
        # with a dispersion of one the variance equals the mean, as in a Poisson
        assert variances[1] == pytest.approx(mean, rel=1e-3)

    def test_a_scalar_mean_is_accepted(self):
        assert conway_maxwell_pmf(1.45, 1.1).shape == (1, MAX_GOALS + 1)

    def test_a_mean_of_zero_does_not_blow_up(self):
        """This is unlikely to happen, but should not be an error."""
        pmf = conway_maxwell_pmf(0.0, 1.1)
        assert pmf.sum() == pytest.approx(1.0)
        assert float(pmf[0][0]) == pytest.approx(1.0)


class TestConwayMaxwellScorelines:
    """The same as `PoissonScorelines`, but the spread can be changed."""

    @pytest.fixture
    def wrapped(self):
        return ConwayMaxwellScorelines(FlatExpectedGoals())

    def test_it_is_narrower_than_a_poisson_by_default(self, wrapped):
        """
        The Premier League has fewer clean sheets and big scores than a Poisson.

        This affects the expected points for defending.
        """
        assert wrapped.dispersion == DEFAULT_GOAL_DISPERSION
        assert wrapped.dispersion > POISSON_DISPERSION
        goals = np.arange(MAX_GOALS + 1)
        narrow = wrapped.predict_score_n_proba(goals, TEAMS[0], TEAMS[1])
        wide = PoissonScorelines(FlatExpectedGoals()).predict_score_n_proba(
            goals, TEAMS[0], TEAMS[1]
        )
        assert float(narrow[0]) < float(wide[0])
        assert float(narrow[1]) > float(wide[1])

    def test_the_distribution_sums_to_one(self, wrapped):
        probabilities = wrapped.predict_score_n_proba(
            np.arange(MAX_GOALS + 1), TEAMS[0], TEAMS[1]
        )
        assert probabilities.sum() == pytest.approx(1.0)

    def test_the_mean_survives_the_wrapping(self, wrapped):
        """Changing the spread must not change the expected goals."""
        goals = np.arange(MAX_GOALS + 1)
        probabilities = wrapped.predict_score_n_proba(goals, TEAMS[0], TEAMS[1])
        assert float((goals * probabilities).sum()) == pytest.approx(
            wrapped.predict_expected_goals(TEAMS[0], TEAMS[1]), rel=1e-6
        )

    def test_negative_goal_counts_have_no_probability(self, wrapped):
        probabilities = wrapped.predict_score_n_proba(
            np.array([-1, 0, 1]), TEAMS[0], TEAMS[1]
        )
        assert float(probabilities[0]) == 0.0
        assert float(probabilities[1]) > 0.0

    def test_counts_above_the_support_read_the_last_bin(self, wrapped):
        """So very high scores are unlikely rather than impossible."""
        probabilities = wrapped.predict_score_n_proba(
            np.array([MAX_GOALS, MAX_GOALS + 3]), TEAMS[0], TEAMS[1]
        )
        assert float(probabilities[0]) > 0.0
        assert float(probabilities[0]) == float(probabilities[1])

    def test_a_dispersion_of_one_is_the_poisson_wrapper(self):
        """It is the same as `PoissonScorelines` if the dispersion is one."""
        poisson_like = ConwayMaxwellScorelines(
            FlatExpectedGoals(), dispersion=POISSON_DISPERSION
        )
        goals = np.arange(MAX_GOALS + 1)
        assert poisson_like.predict_score_n_proba(
            goals, TEAMS[0], TEAMS[1]
        ) == pytest.approx(
            PoissonScorelines(FlatExpectedGoals()).predict_score_n_proba(
                goals, TEAMS[0], TEAMS[1]
            ),
            abs=1e-3,
        )

    def test_everything_else_is_inherited(self, wrapped):
        """Only the spread is different to `PoissonScorelines`."""
        assert isinstance(wrapped, PoissonScorelines)
        outcomes = wrapped.predict_outcome_proba([TEAMS[0]], [TEAMS[1]])
        total = outcomes["home_win"][0] + outcomes["draw"][0] + outcomes["away_win"][0]
        assert total == pytest.approx(1.0, abs=1e-6)
        assert outcomes["home_win"][0] > outcomes["away_win"][0]


def test_a_wrapper_names_the_model_inside_it(wrapped):
    """
    The description of a wrapper includes the model inside it.

    Otherwise two runs with different models but the same wrapper would look the same.
    """
    assert wrapped.describe_component() == "PoissonScorelines(FlatExpectedGoals)"
    assert (
        ConwayMaxwellScorelines(FlatExpectedGoals()).describe_component()
        == "ConwayMaxwellScorelines(FlatExpectedGoals)"
    )


def test_the_wrapped_model_is_reachable(wrapped):
    """
    The model inside the wrapper is available as `.model`.

    `tools/team_ratings.py` uses this to get the attack and defence ratings.
    """
    assert isinstance(wrapped.model, FlatExpectedGoals)
