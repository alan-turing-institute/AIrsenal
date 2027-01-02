"""Tests for finding fixtures and gameweeks, including double gameweeks."""

from datetime import date, datetime

import pytest

from airsenal.db.models import Fixture, Player, PlayerPrediction, Team
from airsenal.db.queries import gameweeks
from airsenal.db.queries.fixtures import find_fixture, get_player_team_from_fixture
from airsenal.db.queries.gameweeks import (
    NoFixtureDataError,
    get_gameweek_by_date,
    is_future_gameweek,
    next_gameweek,
)
from airsenal.db.queries.tags import (
    check_tag_valid,
    get_latest_fixture_tag,
    get_latest_prediction_tag,
)

SEASON = "2526"


@pytest.fixture
def matches(empty_db):
    """ARS play CHE twice and LIV once in gameweek 5, and CHE again in gameweek 6."""
    for team_id, name in enumerate(["ARS", "CHE", "LIV"], start=1):
        empty_db.add(Team(name=name, full_name=name, season=SEASON, team_id=team_id))
    matches = {
        name: Fixture(
            date=f"2026-01-{day}T15:00:00Z",
            gameweek=gameweek,
            home_team=home,
            away_team=away,
            season=SEASON,
            tag="fixtures",
        )
        for name, gameweek, day, home, away in [
            ("home", 5, "03", "ARS", "CHE"),
            ("away", 5, "05", "CHE", "ARS"),
            ("other", 5, "07", "ARS", "LIV"),
            ("next", 6, "10", "ARS", "CHE"),
        ]
    }
    empty_db.add_all(matches.values())
    empty_db.commit()
    return matches


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        ({"was_home": False}, "away"),
        ({"was_home": True, "other_team": "LIV"}, "other"),
        ({"was_home": True, "other_team": "CHE", "gameweek": 5}, "home"),
        ({"other_team": "LIV"}, "other"),
        # the same, with team ids
        ({"team": 1, "other_team": 3}, "other"),
        # several fixtures match, so the date is used
        ({"gameweek": 5, "kickoff_time": "2026-01-05T15:00:00Z"}, "away"),
        ({"gameweek": 5, "kickoff_time": date(2026, 1, 7)}, "other"),
        ({"gameweek": 5, "kickoff_time": datetime(2026, 1, 3, 15)}, "home"),
        # still several, or none
        ({"gameweek": 5}, None),
        ({"gameweek": 5, "kickoff_time": "2026-01-04T15:00:00Z"}, None),
        ({"gameweek": 9}, None),
    ],
)
def test_find_fixture(matches, empty_db, filters, expected):
    found = find_fixture(
        **{"team": "ARS", **filters}, season=SEASON, dbsession=empty_db
    )
    assert found is matches.get(expected)


def test_find_fixture_with_unknown_team_id_raises(matches, empty_db):
    with pytest.raises(ValueError, match="No team with id 9"):
        find_fixture(9, season=SEASON, dbsession=empty_db)


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ({"player_at_home": True}, "ARS"),
        ({"player_at_home": False}, "CHE"),
        ({"opponent": "CHE"}, "ARS"),
        ({"opponent": "ARS"}, "CHE"),
        ({"opponent": 2}, "ARS"),
    ],
)
def test_player_team_from_fixture(matches, empty_db, arguments, expected):
    team = get_player_team_from_fixture(
        matches["home"], **arguments, season=SEASON, dbsession=empty_db
    )
    assert team == expected


@pytest.mark.parametrize(
    ("arguments", "message"),
    [({}, "must be specified"), ({"opponent": "LIV"}, "LIV not in fixture")],
)
def test_player_team_that_cannot_be_found_raises(matches, empty_db, arguments, message):
    with pytest.raises(ValueError, match=message):
        get_player_team_from_fixture(
            matches["home"], **arguments, season=SEASON, dbsession=empty_db
        )


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        (date(2026, 1, 1), 5),
        (date(2026, 1, 7), 5),
        (datetime(2026, 1, 8, 12), 6),
        (date(2026, 1, 11), None),
    ],
)
def test_gameweek_by_date(matches, empty_db, day, expected):
    assert get_gameweek_by_date(day, SEASON, dbsession=empty_db) == expected


@pytest.mark.parametrize(
    ("season", "gameweek", "expected"),
    [
        ("2526", 9, False),
        ("2526", 10, True),
        # not scheduled yet
        ("2526", None, True),
        ("2425", 38, False),
        ("2627", 1, True),
    ],
)
def test_is_future_gameweek(season, gameweek, expected):
    assert (
        is_future_gameweek(gameweek, season, current_season="2526", current_gameweek=10)
        is expected
    )


class TestNextGameweekWithoutFixtures:
    """The API is used if the database has no fixtures, as it is still empty."""

    @pytest.fixture(autouse=True)
    def _use_empty_db(self, monkeypatch, empty_db):
        monkeypatch.setattr(
            gameweeks, "get_session", lambda dbsession=None: dbsession or empty_db
        )

    @pytest.mark.parametrize(
        ("api_fixtures", "expected"),
        [
            # the fixtures haven't been announced yet
            ([], 1),
            ([(1, True), (2, False), (3, False), (None, False)], 2),
            # in the middle of gameweek 2, so it's too late to change your team
            ([(1, True), (2, True), (2, True), (2, False), (3, False)], 3),
            # the season has finished
            ([(37, True), (38, True)], 39),
        ],
        ids=["no fixtures", "between gameweeks", "mid gameweek", "season over"],
    )
    def test_api_fixtures_are_used(self, api_fixtures, expected):
        class FakeFetcher:
            def get_fixture_data(self):
                return [{"event": gw, "finished": done} for gw, done in api_fixtures]

        assert next_gameweek(FakeFetcher()) == expected

    def test_raises_without_a_fetcher(self):
        with pytest.raises(NoFixtureDataError, match="airsenal db create"):
            next_gameweek()


@pytest.fixture
def predictions(matches, empty_db):
    """Two prediction runs, of which only the first is for both gameweeks."""
    player = Player(name="Bob")
    empty_db.add(player)
    empty_db.flush()
    for tag, match in [("run-1", "home"), ("run-1", "next"), ("other-2", "home")]:
        empty_db.add(
            PlayerPrediction(
                player_id=player.player_id,
                fixture_id=matches[match].fixture_id,
                predicted_points=1.0,
                tag=tag,
            )
        )
        empty_db.flush()
    empty_db.commit()


def test_latest_tags(predictions, empty_db):
    assert get_latest_prediction_tag(SEASON, dbsession=empty_db) == "other-2"
    assert get_latest_prediction_tag(SEASON, "run", dbsession=empty_db) == "run-1"
    assert get_latest_fixture_tag(SEASON, dbsession=empty_db) == "fixtures"


def test_latest_tags_of_another_season_raise(predictions, empty_db):
    """The user is told which command to run first."""
    with pytest.raises(RuntimeError, match="airsenal predict"):
        get_latest_prediction_tag("2425", dbsession=empty_db)
    with pytest.raises(RuntimeError, match="No fixtures found"):
        get_latest_fixture_tag("2425", dbsession=empty_db)


@pytest.mark.parametrize(
    ("tag", "gameweeks", "season", "valid"),
    [
        ("run-1", [5, 6], SEASON, True),
        ("run-1", [6], SEASON, True),
        ("run-1", [5, 6, 7], SEASON, False),
        ("other-2", [5, 6], SEASON, False),
        ("run-1", [5, 6], "2425", False),
        ("unknown", [5], SEASON, False),
    ],
)
def test_tag_must_have_predictions_for_every_gameweek(
    predictions, empty_db, tag, gameweeks, season, valid
):
    assert check_tag_valid(tag, gameweeks, season, dbsession=empty_db) is valid
