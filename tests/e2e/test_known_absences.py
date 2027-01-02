"""Tests for absences known in advance, using the small test database."""

import pytest
from sqlalchemy import select

from airsenal.db.models import Fixture, Player, PlayerRisk
from airsenal.db.queries.fixtures import get_fixtures_for_player
from airsenal.db.queries.risks import known_absence_probability
from airsenal.prediction.minutes_models import MINUTES_MODELS
from airsenal.prediction.protocols import MinutesRequest
from tests.e2e.conftest import PAST_SEASONS

SEASON = PAST_SEASONS[-1]
GAMEWEEK = 7


@pytest.fixture
def player(pipeline_db):
    return pipeline_db.scalars(select(Player)).first()


@pytest.fixture
def add_risk(pipeline_db, player):
    added = []

    def _add(kind, gameweek=GAMEWEEK):
        risk = PlayerRisk(
            player_id=player.player_id, season=SEASON, gameweek=gameweek, property=kind
        )
        pipeline_db.add(risk)
        pipeline_db.commit()
        added.append(risk)

    yield _add
    # other tests use the same database
    for risk in added:
        pipeline_db.delete(risk)
    pipeline_db.commit()


@pytest.mark.parametrize("name", sorted(MINUTES_MODELS))
@pytest.mark.parametrize("kind", ["loan_ineligible", "international_duty"])
def test_no_minutes_in_known_absence(pipeline_db, player, add_risk, name, kind):
    add_risk(kind)
    model = MINUTES_MODELS[name]().fit(GAMEWEEK - 1, SEASON, pipeline_db)

    def expected_minutes(gameweek):
        request = MinutesRequest(
            player=player,
            root_gameweek=GAMEWEEK - 1,
            fixture_gameweek=gameweek,
            season=SEASON,
            n_gameweeks=3,
            dbsession=pipeline_db,
        )
        return model.predict(request).expected_minutes

    assert expected_minutes(GAMEWEEK) == 0
    assert expected_minutes(GAMEWEEK + 1) > 0


def test_suspension_risk_is_not_an_absence(pipeline_db, player, add_risk):
    """It only means the player will be suspended if they get another yellow card."""
    add_risk("suspension_risk")
    add_risk("suspension_risk", gameweek=None)
    assert known_absence_probability(player, GAMEWEEK, SEASON, pipeline_db) == 0


def test_loanee_only_misses_one_fixture_in_double_gameweek(
    pipeline_db, player, add_risk
):
    add_risk("loan_ineligible")
    (fixture,) = get_fixtures_for_player(player, [GAMEWEEK], SEASON, pipeline_db)
    extra = Fixture(
        gameweek=GAMEWEEK,
        home_team=fixture.away_team,
        away_team=fixture.home_team,
        season=SEASON,
        tag=fixture.tag,
    )
    pipeline_db.add(extra)
    pipeline_db.commit()
    try:
        assert known_absence_probability(player, GAMEWEEK, SEASON, pipeline_db) == 0.5
    finally:
        pipeline_db.delete(extra)
        pipeline_db.commit()
