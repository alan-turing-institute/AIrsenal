"""Tests for the player and gameweek queries."""

from datetime import date

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from airsenal.db.models import Base, Fixture, Player
from airsenal.db.queries.fixtures import (
    get_gameweek_start_date,
    get_gameweek_start_dates,
)
from airsenal.db.queries.gameweeks import (
    get_gameweek_by_date,
    get_gameweeks_array,
    get_last_complete_gameweek_in_db,
    get_return_gameweek_by_date,
)
from airsenal.db.queries.players import (
    get_player,
    get_player_name,
    require_api_id,
    require_player,
    require_player_from_api_id,
)
from airsenal.db.queries.scores import (
    get_last_complete_gameweek_of_player_scores_in_db,
)
from tests.conftest import TEST_PAST_SEASON, past_data_session_scope, session_scope


def test_get_player_name(fill_players):
    """A player can be looked up by id."""
    with session_scope() as tsession:
        assert get_player_name(1, tsession) == "Bob"


def test_get_player(fill_players):
    """A player can be found by name or by id."""
    with session_scope() as tsession:
        p = get_player("Bob", tsession)
        assert isinstance(p, Player)
        assert p.player_id == 1


def test_require_player_returns_the_same_player_as_get_player(fill_players):
    with session_scope() as tsession:
        assert require_player("Bob", tsession) == get_player("Bob", tsession)


def test_require_player_raises_where_get_player_returns_none(fill_players):
    """Requests to the FPL API can't be made without a player."""
    with session_scope() as tsession, pytest.raises(ValueError, match="not found"):
        require_player("Nobody", tsession)


def test_require_player_from_api_id_finds_the_player(fill_players):
    """The dummy database gives each player an fpl_api_id equal to its player_id."""
    with session_scope() as tsession:
        assert require_player_from_api_id(1, tsession).player_id == 1


def test_require_player_from_api_id_raises_for_an_unknown_id(fill_players):
    with session_scope() as tsession, pytest.raises(ValueError, match="not found"):
        require_player_from_api_id(999999, tsession)


def test_require_api_id_returns_the_api_id(fill_players):
    with session_scope() as tsession:
        assert require_api_id(require_player("Bob", tsession)) == 1


def test_require_api_id_raises_for_a_player_the_api_never_listed(fill_players):
    """Players who are only in past seasons have no FPL API id."""
    with session_scope() as tsession:
        player = require_player("Bob", tsession)
        player.fpl_api_id = None
        with pytest.raises(ValueError, match="no FPL API ID"):
            require_api_id(player)
        tsession.rollback()


def test_get_return_gameweek_by_date():
    with past_data_session_scope() as ts:
        gw = get_return_gameweek_by_date(
            "2020-09-18", "ARS", season=TEST_PAST_SEASON, dbsession=ts
        )
        assert gw == 2

        gw = get_return_gameweek_by_date(
            "2020-09-20T12:34:00Z", "ARS", season=TEST_PAST_SEASON, dbsession=ts
        )
        assert gw == 3


def test_get_gameweek_by_date():
    with past_data_session_scope() as ts:
        gw = get_gameweek_by_date(
            "2020-09-20T12:34:00Z", season=TEST_PAST_SEASON, dbsession=ts
        )
        assert gw == 2


def test_get_last_complete_gameweek_in_db():
    with past_data_session_scope() as ts:
        gw = get_last_complete_gameweek_in_db(season=TEST_PAST_SEASON, dbsession=ts)
        assert gw == 5


def test_player_scores_have_their_own_high_water_mark():
    """
    Player scores can be less up to date than results.

    They are filled separately, so may be missing if there was an error in between. For
    example, the 2021 season in the test database has results up to gameweek 5 but no
    player scores.
    """
    with past_data_session_scope() as ts:
        assert (
            get_last_complete_gameweek_in_db(season=TEST_PAST_SEASON, dbsession=ts) == 5
        )
        assert (
            get_last_complete_gameweek_of_player_scores_in_db(
                season=TEST_PAST_SEASON, dbsession=ts
            )
            == 0
        )


def test_player_scores_high_water_mark_matches_results_when_complete():
    """If no scores are missing, the last gameweek is the same as for results."""
    with past_data_session_scope() as ts:
        assert get_last_complete_gameweek_of_player_scores_in_db(
            season="1718", dbsession=ts
        ) == get_last_complete_gameweek_in_db(season="1718", dbsession=ts)


class TestGetGameweeksArrayIsToldTheWindow:
    """
    Either the number of gameweeks or the last gameweek must be given.

    There is no default, as this should be decided by the run's settings.
    """

    def test_a_window_with_neither_a_length_nor_an_end_is_refused(self):
        with (
            past_data_session_scope() as ts,
            pytest.raises(RuntimeError, match="Specify"),
        ):
            get_gameweeks_array(gameweek_start=1, season=TEST_PAST_SEASON, dbsession=ts)

    def test_a_length_is_enough(self):
        with past_data_session_scope() as ts:
            assert get_gameweeks_array(
                n_gameweeks=3, gameweek_start=1, season=TEST_PAST_SEASON, dbsession=ts
            ) == [1, 2, 3]

    def test_an_end_is_enough(self):
        """The last gameweek is included, as for `--gameweek-end`."""
        with past_data_session_scope() as ts:
            assert get_gameweeks_array(
                gameweek_start=1,
                gameweek_end=4,
                season=TEST_PAST_SEASON,
                dbsession=ts,
            ) == [1, 2, 3, 4]

    def test_a_length_and_the_same_window_named_by_its_ends_agree(self):
        """
        Three gameweeks from gameweek 1 is the same as gameweeks 1 to 3.

        `airsenal replay` also includes the gameweek given by `--gameweek-end`.
        """
        with past_data_session_scope() as ts:
            by_length = get_gameweeks_array(
                n_gameweeks=3, gameweek_start=1, season=TEST_PAST_SEASON, dbsession=ts
            )
            by_ends = get_gameweeks_array(
                gameweek_start=1,
                gameweek_end=3,
                season=TEST_PAST_SEASON,
                dbsession=ts,
            )
        assert by_length == by_ends == [1, 2, 3]

    def test_both_at_once_is_still_refused(self):
        with (
            past_data_session_scope() as ts,
            pytest.raises(RuntimeError, match="Only one"),
        ):
            get_gameweeks_array(
                n_gameweeks=3,
                gameweek_start=1,
                gameweek_end=4,
                season=TEST_PAST_SEASON,
                dbsession=ts,
            )


def _fixture_session(dates):
    """An in-memory database with one fixture on each of `dates`."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    dbsession = sessionmaker(bind=engine)()
    for gameweek, kickoff in dates:
        fixture = Fixture()
        fixture.date = kickoff
        fixture.gameweek = gameweek
        fixture.home_team = "ARS"
        fixture.away_team = "CHE"
        fixture.season = "2425"
        fixture.tag = "test"
        dbsession.add(fixture)
    dbsession.commit()
    return dbsession


def test_a_gameweek_starts_on_its_earliest_fixture():
    """A gameweek's start is the day of its first match."""
    dbsession = _fixture_session(
        [(1, "2024-08-17T14:00:00Z"), (1, "2024-08-16T20:00:00Z")]
    )

    assert get_gameweek_start_dates("2425", dbsession=dbsession) == {
        1: date(2024, 8, 16)
    }
    assert get_gameweek_start_date(1, "2425", dbsession) == date(2024, 8, 16)


def test_a_gameweek_with_no_fixtures_has_no_start_date():
    dbsession = _fixture_session([(1, "2024-08-17T14:00:00Z")])

    assert get_gameweek_start_date(38, "2425", dbsession) is None
    assert 38 not in get_gameweek_start_dates("2425", dbsession=dbsession)
