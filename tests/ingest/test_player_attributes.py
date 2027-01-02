"""
Filling the attributes table from the FPL API.

Each player gets one row for the current gameweek, and one for each gameweek they have
already played. These are added in the same loop, so these tests check that they don't
get mixed up.
"""

from datetime import date, timedelta

import pandas as pd
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from airsenal.core.caching import clear_query_caches
from airsenal.db.models import Base, Fixture, Player, PlayerAttributes, PlayerMapping
from airsenal.ingest import player_attributes as attributes_module
from airsenal.ingest.attributes_history import Availability
from airsenal.ingest.player_attributes import (
    MAX_DAYS_OVERDUE,
    fill_attributes_table_from_api,
    fill_attributes_table_from_file,
    fill_availability_for_season,
    parse_return_date,
)

SEASON = "2425"
GAMEWEEK_BEING_FILLED = 5
PLAYED_IN = [1, 2, 3, 4]


@pytest.fixture
def dbsession():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    # `autoflush=False` is important, as in `db.session.create_session`. It means that
    # queries don't include rows that have been added but not committed.
    session = sessionmaker(bind=engine, autoflush=False)()
    for api_id in (101, 102):
        player = Player()
        player.player_id = api_id - 100
        player.fpl_api_id = api_id
        player.name = f"Player {api_id}"
        session.add(player)
    session.commit()
    yield session
    session.close()


def test_player_with_two_names_is_added_once(dbsession):
    """A past season's file can have the same player with two different spellings."""
    rows = [{"gameweek": "1", "value": "45", "played_for": "BRE", "position": "MID"}]
    mapping = PlayerMapping()
    mapping.player_id = 1
    mapping.alt_name = "Old Spelling"
    dbsession.add(mapping)
    dbsession.commit()

    fill_attributes_table_from_file(
        {"Player 101": rows, "Old Spelling": rows}, season=SEASON, dbsession=dbsession
    )
    assert len(dbsession.scalars(select(PlayerAttributes)).all()) == 1


class FakeFetcher:
    """The parts of FPLDataFetcher used by `fill_attributes_table_from_api`."""

    def __init__(self, api_ids):
        self._api_ids = api_ids

    def get_current_summary_data(self):
        return {"total_players": 1_000_000}

    def get_region_names(self):
        return {241: "England"}

    def get_player_summary_data(self):
        return {
            api_id: {
                "element_type": 3,
                "now_cost": 50 + api_id,
                "team": 1,
                "selected_by_percent": "10.0",
                "transfers_in": 100,
                "transfers_out": 50,
                "news": "",
                "chance_of_playing_next_round": None,
                "opta_code": f"p{api_id}",
                "status": "d",
                "penalties_order": 1,
                "direct_freekicks_order": None,
                "corners_and_indirect_freekicks_order": 2,
                "ep_next": "4.5",
                "birth_date": "2000-01-31",
                "region": 241,
                "team_join_date": "2024-07-01",
            }
            for api_id in self._api_ids
        }

    def get_gameweek_data_for_player(self, player_api_id, gameweek=None):  # noqa: ARG002
        """Data for every gameweek the player has played, by gameweek."""
        return {
            played_in: [
                {
                    "round": played_in,
                    "value": 50,
                    "opponent_team": 2,
                    "was_home": True,
                    "kickoff_time": "2024-09-01T14:00:00Z",
                    "transfers_balance": 0,
                    "selected": 1,
                    "transfers_in": 0,
                    "transfers_out": 0,
                }
            ]
            for played_in in PLAYED_IN
        }


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setattr(
        attributes_module, "get_fetcher", lambda: FakeFetcher([101, 102])
    )
    monkeypatch.setattr(
        attributes_module, "next_gameweek", lambda *a, **k: GAMEWEEK_BEING_FILLED
    )
    monkeypatch.setattr(attributes_module, "get_team_name", lambda *a, **k: "ARS")
    # Past gameweeks are skipped if the fixture isn't found, as it's needed to get the
    # player's team
    monkeypatch.setattr(attributes_module, "find_fixture", lambda *a, **k: None)


def current_rows(dbsession):
    """The attributes added for the current gameweek, by player."""
    rows = dbsession.scalars(
        select(PlayerAttributes).where(
            PlayerAttributes.gameweek == GAMEWEEK_BEING_FILLED
        )
    ).all()
    return {row.player_id: row for row in rows}


def test_every_player_has_row_for_current_gameweek(dbsession, api):
    """The gameweek should not be affected by the previous player's history."""
    fill_attributes_table_from_api(SEASON, dbsession=dbsession)
    assert sorted(current_rows(dbsession)) == [1, 2]


def test_each_row_has_correct_player_price(dbsession, api):
    """Each player's row has their own price."""
    fill_attributes_table_from_api(SEASON, dbsession=dbsession)
    rows = current_rows(dbsession)
    assert rows[1].price == 151
    assert rows[2].price == 152


def test_current_gameweek_has_live_fields(dbsession, api):
    """Status, set-piece orders and FPL's expected points, with nulls kept as nulls."""
    fill_attributes_table_from_api(SEASON, dbsession=dbsession)
    row = current_rows(dbsession)[1]
    assert row.status == "d"
    assert row.penalties_order == 1
    assert row.direct_freekicks_order is None
    assert row.corners_and_indirect_freekicks_order == 2
    assert row.fpl_expected_points == 4.5
    assert row.team_join_date == "2024-07-01"


def test_player_birth_date_and_region(dbsession, api):
    """The region id is stored by name."""
    fill_attributes_table_from_api(SEASON, dbsession=dbsession)
    player = dbsession.get(Player, 1)
    assert player.birth_date == "2000-01-31"
    assert player.region == "England"


def test_no_row_for_past_gameweek_without_fixture(dbsession, api):
    """
    Rows are only added for past gameweeks if the fixture is found.

    There are no fixtures here, so any row for a past gameweek must be the current
    gameweek's data in the wrong place.
    """
    fill_attributes_table_from_api(SEASON, dbsession=dbsession)
    written = dbsession.scalars(
        select(PlayerAttributes.gameweek).where(
            PlayerAttributes.gameweek != GAMEWEEK_BEING_FILLED
        )
    ).all()
    assert written == []


# --------------------------------------- combining the two availability sources


AVAILABILITY_SEASON = "2526"
AVAILABILITY_GAMEWEEK_DATES = {
    1: "2025-08-16T14:00:00Z",
    2: "2025-08-23T14:00:00Z",
}


@pytest.fixture
def availability_db(monkeypatch):
    """One player with a row in each of two gameweeks, and a fixture for each."""
    clear_query_caches()
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()

    player = Player()
    player.player_id = 1
    player.name = "Bob"
    player.opta_code = "p1"
    session.add(player)
    for gameweek, kickoff in AVAILABILITY_GAMEWEEK_DATES.items():
        fixture = Fixture()
        fixture.date = kickoff
        fixture.gameweek = gameweek
        fixture.home_team = "ARS"
        fixture.away_team = "CHE"
        fixture.season = AVAILABILITY_SEASON
        fixture.tag = "test"
        session.add(fixture)

        attributes = PlayerAttributes()
        attributes.player = player
        attributes.player_id = 1
        attributes.season = AVAILABILITY_SEASON
        attributes.gameweek = gameweek
        attributes.price = 50
        attributes.team = "ARS"
        attributes.position = "MID"
        session.add(attributes)
    session.commit()
    yield session
    session.close()
    clear_query_caches()


def _fake_history(monkeypatch, rows):
    frame = pd.DataFrame(
        rows,
        columns=[
            "day",
            "opta_code",
            "player",
            "news",
            "chance_of_playing_next_round",
            "return_gameweek",
        ],
    )
    monkeypatch.setattr(
        attributes_module, "load_attributes_history", lambda *a, **k: frame
    )


def _absences(monkeypatch, availability):
    monkeypatch.setattr(
        attributes_module,
        "get_availability_from_absences",
        lambda *a, **k: dict(availability),
    )


def test_history_is_used_instead_of_absences(availability_db, monkeypatch):
    """
    The history is used instead of the absences csv if a gameweek is in both.

    The history is what the FPL API said at the time, whereas the absences are from
    Transfermarkt after the season. This includes when the API said the player was fit.
    """
    _absences(
        monkeypatch,
        {
            (1, 1): Availability("Scraped injury", 0, 3),
            (1, 2): Availability("Scraped injury", 0, 3),
        },
    )
    _fake_history(monkeypatch, [(date(2025, 8, 16), "p1", "Bob", None, 100, None)])

    fill_availability_for_season(AVAILABILITY_SEASON, availability_db)

    rows = {
        row.gameweek: row
        for row in availability_db.scalars(select(PlayerAttributes)).all()
    }
    assert rows[1].chance_of_playing_next_round == 100
    assert rows[1].news is None
    # gameweek 2 is not in the history, so the absences csv is used
    assert rows[2].chance_of_playing_next_round == 0
    assert rows[2].news == "Scraped injury"


def test_absences_used_for_gameweeks_missing_from_history(availability_db, monkeypatch):
    """The daily data doesn't include the first few gameweeks of 25/26."""
    _absences(monkeypatch, {(1, 1): Availability("Knee injury", 0, 2)})
    _fake_history(monkeypatch, [])

    fill_availability_for_season(AVAILABILITY_SEASON, availability_db)

    player = availability_db.get(Player, 1)
    assert player.is_injured_or_suspended(AVAILABILITY_SEASON, 1, 1)
    assert not player.is_injured_or_suspended(AVAILABILITY_SEASON, 2, 2)


# ------------- the window between a deadline passing and the first kickoff ---


class DeadlinePassedFetcher(FakeFetcher):
    """
    The API between a gameweek's deadline and its first match.

    The gameweek is already in every player's history, with their price and ownership at
    the deadline, but is still the `next_gameweek` as no matches have started.
    """

    def get_gameweek_data_for_player(self, player_api_id, gameweek=None):  # noqa: ARG002
        return {
            played_in: [
                {
                    "round": played_in,
                    "value": 50,
                    "opponent_team": 2,
                    "was_home": True,
                    "kickoff_time": "2024-09-01T14:00:00Z",
                    "transfers_balance": 0,
                    "selected": 1,
                    "transfers_in": 0,
                    "transfers_out": 0,
                }
            ]
            for played_in in [*PLAYED_IN, GAMEWEEK_BEING_FILLED]
        }


@pytest.fixture
def api_mid_deadline(monkeypatch):
    """As `api`, but the players' history includes the current gameweek."""
    monkeypatch.setattr(
        attributes_module, "get_fetcher", lambda: DeadlinePassedFetcher([101, 102])
    )
    monkeypatch.setattr(
        attributes_module, "next_gameweek", lambda *a, **k: GAMEWEEK_BEING_FILLED
    )
    monkeypatch.setattr(attributes_module, "get_team_name", lambda *a, **k: "ARS")
    monkeypatch.setattr(attributes_module, "find_fixture", lambda *a, **k: object())
    monkeypatch.setattr(
        attributes_module, "get_player_team_from_fixture", lambda *a, **k: "ARS"
    )


def test_current_gameweek_has_one_row_per_player(dbsession, api_mid_deadline):
    """
    After the deadline, the current gameweek is also in the player's history.

    The row from the summary data hasn't been committed, so queries don't find it. But
    adding a second row would break the unique constraint on (player, season, gameweek).
    """
    fill_attributes_table_from_api(SEASON, dbsession=dbsession)

    rows = dbsession.scalars(
        select(PlayerAttributes).where(
            PlayerAttributes.gameweek == GAMEWEEK_BEING_FILLED
        )
    ).all()
    assert sorted(row.player_id for row in rows) == [1, 2]


def test_current_gameweek_uses_summary_data(dbsession, api_mid_deadline):
    """
    The summary data has the latest price, news and chance of playing.

    The history only has the price at the deadline, and nothing about availability.
    """
    fill_attributes_table_from_api(SEASON, dbsession=dbsession)

    rows = current_rows(dbsession)
    assert rows[1].price == 151
    assert rows[2].price == 152


@pytest.mark.parametrize("days", [-MAX_DAYS_OVERDUE, -5, -1, 0, 1, 100, 300])
@pytest.mark.parametrize("news", ["Knee injury - Expected back", "Suspended until"])
def test_return_date_can_be_recently_passed(news, days):
    expected = date.today() + timedelta(days=days)
    return_date = parse_return_date(f"{news} {expected:%d %b}")
    assert return_date is not None
    assert return_date.date() == expected


@pytest.mark.parametrize("days", [MAX_DAYS_OVERDUE + 1, 30, 60])
def test_return_date_that_passed_long_ago_is_next_year(days):
    passed = date.today() - timedelta(days=days)
    return_date = parse_return_date(f"Knee injury - Expected back {passed:%d %b}")
    assert return_date is not None
    assert (return_date.year, return_date.month, return_date.day) == (
        passed.year + 1,
        passed.month,
        passed.day,
    )
