"""
A player's availability in `PlayerScore` is from the day of the match.

This is different to `PlayerAttributes`, which has their availability at the gameweek's
deadline, when you pick your squad. In a double gameweek a player has one row in
`PlayerAttributes` but two in `PlayerScore`.
"""

import datetime
from contextlib import contextmanager

import pandas as pd
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from airsenal.core.caching import clear_query_caches
from airsenal.db.models import (
    Base,
    Fixture,
    Player,
    PlayerAttributes,
    PlayerScore,
    Result,
)
from airsenal.ingest import player_scores
from airsenal.ingest.player_scores import (
    fill_playerscores_from_api,
    get_availability_for_fixture,
    get_status_from_attributes_history,
)

SEASON = "2526"
GAMEWEEK = 5
# A gameweek with matches over three days
KICKOFFS = ["2025-09-20T14:00:00Z", "2025-09-21T14:00:00Z", "2025-09-22T20:00:00Z"]


@contextmanager
def _session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    dbsession = sessionmaker(bind=engine)()
    try:
        yield dbsession
    finally:
        dbsession.close()


@pytest.fixture
def dbsession():
    clear_query_caches()
    with _session() as dbsession:
        for kickoff in KICKOFFS:
            fixture = Fixture()
            fixture.date = kickoff
            fixture.gameweek = GAMEWEEK
            fixture.home_team = "ARS"
            fixture.away_team = "CHE"
            fixture.season = SEASON
            fixture.tag = "test"
            dbsession.add(fixture)
        dbsession.commit()
        yield dbsession
    clear_query_caches()


def _player():
    player = Player()
    player.player_id = 1
    player.name = "Bob"
    player.opta_code = "p1"
    return player


def _history(rows):
    """The player's rows from the attributes history."""
    frame = pd.DataFrame(rows, columns=["day", "news", "chance_of_playing_next_round"])
    frame["chance_of_playing_next_round"] = frame[
        "chance_of_playing_next_round"
    ].astype("float64")
    return frame


def _fixture_on(dbsession, kickoff):
    return dbsession.query(Fixture).filter(Fixture.date == kickoff).one()


def test_the_status_is_the_one_on_the_day_of_that_kickoff(dbsession):
    """
    A player can be ruled out after the gameweek has started.

    For a match on Monday night, we want to know whether they were fit on Monday, rather
    than when the gameweek started on Saturday.
    """
    history = _history(
        [
            (datetime.date(2025, 9, 20), None, 100),
            (datetime.date(2025, 9, 21), "Knock", 75),
            (datetime.date(2025, 9, 22), "Hamstring injury", 0),
        ]
    )

    monday = _fixture_on(dbsession, KICKOFFS[2])
    assert get_status_from_attributes_history(
        _player(), monday, history, dbsession
    ) == ("Hamstring injury", 0)

    saturday = _fixture_on(dbsession, KICKOFFS[0])
    assert get_status_from_attributes_history(
        _player(), saturday, history, dbsession
    ) == (None, 100)


def test_known_future_unavailability_is_read_from_the_deadline_instead(dbsession):
    """
    News about international duty can be for the *next* gameweek, not this one.

    Otherwise a player could be marked as unavailable for a match they played in. For
    these types of news, the availability at the deadline is used instead.
    """
    history = _history(
        [
            (datetime.date(2025, 9, 20), None, 100),
            (datetime.date(2025, 9, 22), "On international duty", 0),
        ]
    )

    monday = _fixture_on(dbsession, KICKOFFS[2])

    assert get_status_from_attributes_history(
        _player(), monday, history, dbsession
    ) == (None, 100)


def test_an_ordinary_injury_on_match_day_is_not_second_guessed(dbsession):
    """The deadline is only used for news about the next gameweek."""
    history = _history(
        [
            (datetime.date(2025, 9, 20), None, 100),
            (datetime.date(2025, 9, 22), "Hamstring injury", 0),
        ]
    )

    monday = _fixture_on(dbsession, KICKOFFS[2])

    assert get_status_from_attributes_history(
        _player(), monday, history, dbsession
    ) == ("Hamstring injury", 0)


def test_a_match_before_the_daily_dump_started_has_no_status(dbsession):
    """The history starts on 12 September 2025."""
    fixture = Fixture()
    fixture.date = "2025-08-16T14:00:00Z"
    fixture.gameweek = 1
    fixture.home_team = "ARS"
    fixture.away_team = "CHE"
    fixture.season = SEASON
    fixture.tag = "test"
    dbsession.add(fixture)
    dbsession.commit()
    history = _history([(datetime.date(2025, 8, 16), "Knee injury", 0)])

    assert get_status_from_attributes_history(
        _player(), fixture, history, dbsession
    ) == (None, None)


# ------------------------- falling back to the gameweek's attributes row ---


def _attributes(dbsession, gameweek, news, chance, return_gameweek=None):
    row = PlayerAttributes()
    row.player_id = 1
    row.season = SEASON
    row.gameweek = gameweek
    row.price = 50
    row.team = "ARS"
    row.position = "MID"
    row.news = news
    row.chance_of_playing_next_round = chance
    row.return_gameweek = return_gameweek
    dbsession.add(row)
    dbsession.commit()


def test_a_season_before_the_history_falls_back_to_the_attributes_row(dbsession):
    """
    The attributes have the absences from Transfermarkt, for seasons before 2526.

    Without them, `exclude_unavailable` would count matches a player missed through
    injury in their recent minutes.
    """
    player = _player()
    dbsession.add(player)
    _attributes(dbsession, GAMEWEEK, "Knee injury", 0, 8)
    history = _history([])
    monday = _fixture_on(dbsession, KICKOFFS[2])

    assert get_availability_for_fixture(player, monday, history, dbsession) == (
        "Knee injury",
        0,
    )


def test_the_history_wins_where_it_covers_the_day(dbsession):
    """The history is from the day of the match, but the attributes are not."""
    player = _player()
    dbsession.add(player)
    _attributes(dbsession, GAMEWEEK, "Scraped injury", 0, 8)
    history = _history([(datetime.date(2025, 9, 22), None, 100)])
    monday = _fixture_on(dbsession, KICKOFFS[2])

    assert get_availability_for_fixture(player, monday, history, dbsession) == (
        None,
        100,
    )


def test_a_day_the_history_covers_but_has_nothing_to_say_is_still_an_answer(dbsession):
    """
    If the history has no news for a player that day, they were available.

    The attributes are only used for days that are missing from the history.
    """
    player = _player()
    dbsession.add(player)
    _attributes(dbsession, GAMEWEEK, "Scraped injury", 0, 8)
    history = _history([(datetime.date(2025, 9, 22), None, None)])
    monday = _fixture_on(dbsession, KICKOFFS[2])

    assert get_availability_for_fixture(player, monday, history, dbsession) == (
        None,
        None,
    )


def test_no_attributes_row_for_the_gameweek_means_no_status(dbsession):
    player = _player()
    dbsession.add(player)
    dbsession.commit()
    monday = _fixture_on(dbsession, KICKOFFS[2])

    assert get_availability_for_fixture(player, monday, _history([]), dbsession) == (
        None,
        None,
    )


def test_an_opponent_from_the_api_is_named_from_that_season(monkeypatch, dbsession):
    """Team ids change each season, so the opponent must be from the same season."""
    past_season = "2425"

    class Fetcher:
        def get_player_summary_data(self):
            return {1: {}}

        def get_gameweek_data_for_player(self, _player_api_id):
            return {GAMEWEEK: [{"opponent_team": 3}]}

    lookups = []

    def record_team_name(team_id, season="unset", dbsession="unset"):
        lookups.append((team_id, season, dbsession))

    monkeypatch.setattr(player_scores, "get_fetcher", Fetcher)
    monkeypatch.setattr(player_scores, "load_attributes_history", lambda _season: None)
    monkeypatch.setattr(
        player_scores, "get_player_from_api_id", lambda _api_id, **_kwargs: _player()
    )
    monkeypatch.setattr(
        player_scores, "_attributes_for_player", lambda _p, _attributes: None
    )
    monkeypatch.setattr(player_scores, "get_team_name", record_team_name)

    fill_playerscores_from_api(
        past_season, gameweek_end=GAMEWEEK + 1, dbsession=dbsession
    )

    assert lookups == [(3, past_season, dbsession)]


def test_whether_a_player_started_is_copied_from_the_match_data(monkeypatch, dbsession):
    """`starts` has the same name in the API and the packaged files."""
    monkeypatch.setattr(
        player_scores, "get_availability_for_fixture", lambda *_a: (None, None)
    )
    score = PlayerScore()
    data = dict.fromkeys(player_scores._API_STATS.values(), 0) | {"starts": 1}

    player_scores._fill_score(
        score,
        data,
        player_scores._API_STATS,
        player_scores._extended_features(),
        None,
        _fixture_on(dbsession, KICKOFFS[0]),
        Result(),
        "CHE",
        _player(),
        "ARS",
        dbsession,
    )

    assert score.starts == 1
