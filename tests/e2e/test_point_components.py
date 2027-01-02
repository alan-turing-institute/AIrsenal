"""
Tests for every point component, using the small test database.

These run for everything in `POINT_COMPONENTS`, so new components are tested
automatically. The last two tests check that components from outside the package can be
used, and that turning one off changes the predictions.
"""

import math

import pytest
from sqlalchemy import select

from airsenal.db.models import PlayerPrediction
from airsenal.game.enums import Position
from airsenal.prediction.minutes_models import build_minutes_model
from airsenal.prediction.player_models import build_player_model
from airsenal.prediction.point_components import (
    POINT_COMPONENTS,
    PointsConfig,
    build_point_component,
)
from airsenal.prediction.points_models import ComponentPointsModel
from airsenal.prediction.predict import predict_points
from airsenal.prediction.protocols import ComponentRequest
from airsenal.prediction.team_models import build_team_model
from tests.e2e.conftest import FUTURE_GAMEWEEKS, PAST_SEASONS, SEASON

FIT_GAMEWEEK = 8
FIT_SEASON = PAST_SEASONS[-1]


def a_request(position=Position.MID, minutes=90.0):
    return ComponentRequest(
        player_id=1,
        position=position,
        minutes=minutes,
        team_score_probability={0: 0.4, 1: 0.4, 2: 0.2},
        team_concede_probability={0: 0.5, 1: 0.3, 2: 0.2},
        prob_score=0.1,
        prob_assist=0.1,
    )


@pytest.mark.parametrize("name", sorted(POINT_COMPONENTS))
def test_every_component_can_be_fitted_and_predicts_points(pipeline_db, name):
    component = build_point_component(name)
    fitted = component.fit(FIT_GAMEWEEK, FIT_SEASON, pipeline_db)
    assert fitted is component, "fit returns self, like the other models"
    assert component.name == name
    for position in Position:
        points = component.expected_points(a_request(position=position))
        assert math.isfinite(points)


@pytest.mark.parametrize("name", sorted(POINT_COMPONENTS))
def test_every_component_is_zero_for_zero_minutes(pipeline_db, name):
    """
    Every component gives zero points for zero minutes.

    The points calculation relies on this, as it doesn't use the components for players
    with no recent minutes.
    """
    component = build_point_component(name).fit(FIT_GAMEWEEK, FIT_SEASON, pipeline_db)
    for position in Position:
        assert (
            component.expected_points(a_request(position=position, minutes=0.0)) == 0.0
        )


class DoubleAppearance:
    """A component that isn't in the table: two points for any appearance."""

    name = "double_appearance"

    def __init__(self):
        self.fitted_at = None

    def fit(self, gameweek, season, dbsession):  # noqa: ARG002
        self.fitted_at = (gameweek, season)
        return self

    def expected_points(self, request):
        return 2.0 if request.minutes > 0 else 0.0


def test_custom_component_can_be_used(pipeline_db):
    """
    A component doesn't need to be in the table to be used.

    So you can define your own in a notebook, for example.
    """
    component = DoubleAppearance()
    tag = predict_points(
        gameweeks=FUTURE_GAMEWEEKS[:1],
        season=SEASON,
        points_model=ComponentPointsModel(
            team_model=build_team_model("constant"),
            player_model=build_player_model("constant"),
            minutes_model=build_minutes_model("recent"),
            components=[component],
        ),
        dbsession=pipeline_db,
    )
    assert component.fitted_at == (FUTURE_GAMEWEEKS[0], SEASON)
    points = pipeline_db.scalars(
        select(PlayerPrediction.predicted_points).where(PlayerPrediction.tag == tag)
    ).all()
    assert points
    # There are no other components, so everyone who plays gets two points. The
    # `weighted` minutes model would give a chance of playing in between 0 and 1.
    assert set(points) <= {0.0, 2.0}
    assert 2.0 in set(points)


def test_disabled_component_is_not_in_total(pipeline_db):
    """`PointsConfig` sets which components are included."""
    assert PointsConfig().component_names() == list(POINT_COMPONENTS)
    without = PointsConfig(bonus=False).component_names()
    assert "bonus" not in without
    assert "attacking" in without

    tags = {}
    for label, config in (
        ("all", PointsConfig()),
        ("no_bonus", PointsConfig(bonus=False)),
    ):
        tags[label] = predict_points(
            gameweeks=FUTURE_GAMEWEEKS[:1],
            season=SEASON,
            points_model=ComponentPointsModel(
                team_model=build_team_model("constant"),
                player_model=build_player_model("constant"),
                points=config,
            ),
            dbsession=pipeline_db,
        )
    totals = {
        label: sum(
            pipeline_db.scalars(
                select(PlayerPrediction.predicted_points).where(
                    PlayerPrediction.tag == tag
                )
            ).all()
        )
        for label, tag in tags.items()
    }
    # bonus points are never negative, so the total must be lower without them
    assert totals["no_bonus"] < totals["all"]
