"""
Scoring the different parts of a points prediction.

Minutes, goal and assist shares, and point components are each scored separately, if the
model predicts them. Otherwise only the total points are scored.
"""

import pytest

from airsenal.prediction.evaluation import (
    BreakdownScore,
    ErrorScore,
    score_prediction_breakdown,
)
from airsenal.prediction.protocols import (
    InvolvementShare,
    PointsPrediction,
    PointsRequest,
)

SEASON = "2526"


class Fixture:
    """The parts of a fixture used for scoring."""

    def __init__(self, gameweek=1):
        self.gameweek = gameweek
        self.fixture_id = 1
        self.home_team = "AWAY"
        self.away_team = "HOME"


class Player:
    def __init__(self, position="MID"):
        self.player_id = 1
        self._position = position

    def position(self, season):  # noqa: ARG002
        return self._position


class Performance:
    """
    The parts of a `PlayerScore` used for scoring and splitting points.

    We can't use the real `PlayerScore`, as SQLAlchemy doesn't allow its `player` and
    `fixture` to be fake objects.
    """

    def __init__(
        self, points=2, minutes=90, goals=0, assists=0, team_goals=0, **kwargs
    ):
        self.player_id = 1
        self.points = points
        self.minutes = minutes
        self.goals = goals
        self.assists = assists
        self.bonus = kwargs.get("bonus", 0)
        self.conceded = kwargs.get("conceded", 0)
        self.clean_sheets = kwargs.get("clean_sheets", 0)
        self.saves = 0
        self.yellow_cards = 0
        self.red_cards = 0
        self.own_goals = 0
        self.penalties_saved = 0
        self.penalties_missed = 0
        self.defensive_contribution = kwargs.get("defensive_contribution")
        self.opponent = "AWAY"
        self.fixture = Fixture()
        self.player = Player(kwargs.get("position", "MID"))
        self.result = type("R", (), {"away_score": team_goals, "home_score": 0})()


class StubModel:
    """A fake points model that returns the given prediction."""

    def __init__(self, prediction):
        self.prediction = prediction
        self.asked = []

    def fit(self, request):  # noqa: ARG002
        return self

    def predict(self, request: PointsRequest) -> PointsPrediction:
        self.asked.append(request)
        return self.prediction


def score(prediction, performances):
    return score_prediction_breakdown(
        StubModel(prediction),
        performances,
        root_gameweek=1,
        season=SEASON,
        dbsession=None,
    )


def test_a_model_that_reports_only_a_total_is_scored_only_on_it():
    """
    A model can predict total points directly, without any of the other parts.

    So it has no scores for minutes, shares or components.
    """
    result = score(PointsPrediction(expected_points=5.0), [Performance(points=2)])
    assert result.points.n_observations == 1
    assert result.points.mean_absolute_error == pytest.approx(3.0)
    assert result.minutes is None
    assert result.involvement is None
    assert result.components is None


def test_reported_minutes_are_scored_against_what_was_played():
    result = score(
        PointsPrediction(expected_points=2.0, expected_minutes=70.0),
        [Performance(minutes=45)],
    )
    assert result.minutes is not None
    assert result.minutes.mean_absolute_error == pytest.approx(25.0)


def test_reported_shares_are_scored_at_the_minutes_actually_played():
    """
    Shares are scored with a player's actual minutes, not their predicted minutes.

    Here a player is predicted to score all their team's goals and plays half the match.
    The team scores two, so they are expected to score one, which they do.
    """
    result = score(
        PointsPrediction(
            expected_points=2.0,
            expected_minutes=90.0,
            involvement=InvolvementShare(prob_score=1.0, prob_assist=0.0),
        ),
        [Performance(minutes=45, goals=1, team_goals=2)],
    )
    assert result.involvement is not None
    assert result.involvement.mean_absolute_error_goals == pytest.approx(0.0)


def test_each_reported_component_is_scored_against_its_own_outcome():
    """Three appearance points were predicted instead of two, so the error is one."""
    result = score(
        PointsPrediction(
            expected_points=5.0,
            components={"appearance": 3.0, "attacking": 2.0},
        ),
        [Performance(points=2, goals=0, conceded=1)],
    )
    assert result.components is not None
    assert result.components["appearance"].mean_absolute_error == pytest.approx(1.0)
    # they had no attacking points, but were predicted two
    assert result.components["attacking"].mean_absolute_error == pytest.approx(2.0)


def test_a_component_the_outcome_has_no_view_on_is_left_alone():
    """`def_con` can't be scored before 25/26, as there is no data for it."""
    result = score(
        PointsPrediction(expected_points=2.0, components={"def_con": 1.0}),
        [Performance(points=2, conceded=1)],
    )
    assert result.components == {}


def test_scores_add_across_performances():
    result = score(
        PointsPrediction(expected_points=4.0, expected_minutes=90.0),
        [Performance(points=2, conceded=1), Performance(points=6, conceded=1)],
    )
    assert result.points.n_observations == 2
    assert result.points.mean_absolute_error == pytest.approx(2.0)
    assert result.minutes is not None
    assert result.minutes.n_observations == 2


def test_adding_a_reported_part_to_an_unreported_one_keeps_it():
    """Scores can be added if only one of them includes minutes."""
    reported = BreakdownScore(minutes=ErrorScore(10.0, 1))
    unreported = BreakdownScore()
    assert (reported + unreported).minutes == ErrorScore(10.0, 1)
    assert (unreported + reported).minutes == ErrorScore(10.0, 1)
    assert (unreported + unreported).minutes is None


def test_an_empty_error_score_is_a_number_not_a_crash():
    assert ErrorScore().mean_absolute_error == 0.0


def test_a_fixture_with_no_gameweek_is_skipped():
    scores = [Performance()]
    scores[0].fixture.gameweek = None
    result = score(PointsPrediction(expected_points=1.0), scores)
    assert result.points.n_observations == 0
    assert result.points.n_skipped == 1
