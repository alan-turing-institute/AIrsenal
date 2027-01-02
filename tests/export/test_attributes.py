"""Tests for the daily job that saves every player's price and availability."""

import csv
from datetime import datetime

import pytest

from airsenal.core.data_files import data_file
from airsenal.core.dates import parse_date
from airsenal.db.models import Fixture
from airsenal.db.queries.gameweeks import get_return_gameweek_by_date
from airsenal.export import attributes
from airsenal.export.attributes import (
    save_attributes,
    save_attributes_from_api,
    season_is_active,
)
from airsenal.game.season import CURRENT_SEASON
from airsenal.ingest.attributes_history import _read_history_csv

TEAMS = {1: "ARS", 2: "CHE", 3: "LIV"}
# (gameweek, kickoff, home, away). ARS have a double in gameweek 2, and LIV a blank.
FIXTURES = [
    (1, "2026-01-03T15:00:00Z", 1, 3),
    (2, "2026-01-10T15:00:00Z", 1, 2),
    (2, "2026-01-14T19:45:00Z", 2, 1),
    (3, "2026-01-17T15:00:00Z", 3, 1),
]
NO_GAMEWEEK = (None, "2026-01-04T15:00:00Z", 1, 3)
NO_DATE = (None, None, 2, 3)


def event(gameweek, deadline, is_current=False, finished=False):
    return {
        "id": gameweek,
        "deadline_time": deadline,
        "is_current": is_current,
        "finished": finished,
    }


class FakeFetcher:
    def __init__(self, events=()):
        self.events = list(events)
        self.players = {
            7: {
                "first_name": "Bob",
                "second_name": "Smith",
                "opta_code": "p7",
                "element_type": 3,
                "now_cost": 55,
                "team": 1,
                "selected_by_percent": "12.5",
                "transfers_in": 30,
                "transfers_out": 10,
                "news": "",
                "chance_of_playing_next_round": None,
            }
        }

    def get_current_summary_data(self):
        return {
            "events": self.events,
            "total_players": 1000,
            "teams": [{"id": i, "short_name": name} for i, name in TEAMS.items()],
        }

    def get_fixture_data(self):
        """The matches aren't in date order, and one has no gameweek yet."""
        return [
            {"event": gw, "kickoff_time": kickoff, "team_h": home, "team_a": away}
            for gw, kickoff, home, away in [*reversed(FIXTURES), NO_GAMEWEEK, NO_DATE]
        ]

    def get_player_summary_data(self):
        return self.players


@pytest.mark.parametrize(
    ("now", "events", "active"),
    [
        # the off-season, even if there are deadlines
        ("2026-06-30", [event(1, "2026-07-01T10:00:00Z")], False),
        # during a gameweek, even if the next deadline is a long time away
        (
            "2026-01-03",
            [
                event(1, "2026-01-03T10:00:00Z", is_current=True),
                event(2, "2026-03-01T10:00:00Z"),
            ],
            True,
        ),
        # between gameweeks, with the next deadline 14 or 15 days away
        ("2026-01-03", [event(2, "2026-01-17T10:00:00Z")], True),
        ("2026-01-03", [event(2, "2026-01-18T10:00:00Z")], False),
        # after the last gameweek
        (
            "2026-05-28",
            [event(38, "2026-05-24T10:00:00Z", is_current=True, finished=True)],
            False,
        ),
    ],
    ids=["off-season", "mid gameweek", "14 days", "15 days", "season over"],
)
def test_season_is_active(now, events, active):
    fetcher = FakeFetcher(events)
    assert season_is_active(datetime.fromisoformat(now), fetcher) is active


@pytest.fixture
def saved(monkeypatch, tmp_path):
    """Save the attributes to a temporary file, and return all of its rows."""
    monkeypatch.setattr(attributes, "data_file", lambda name: tmp_path / name)
    monkeypatch.setattr(attributes, "next_gameweek", lambda **_: 2)
    path = tmp_path / f"player_attributes_history_{CURRENT_SEASON}.csv"

    def save(fetcher, day="2026-01-05"):
        save_attributes_from_api(datetime.fromisoformat(day), fetcher)
        with path.open() as f:
            return list(csv.DictReader(f))

    save.path = path
    return save


def test_attributes_are_saved(saved):
    (row,) = saved(FakeFetcher())
    assert row == {
        "timestamp": "2026-01-05T00:00:00",
        "season": CURRENT_SEASON,
        "gameweek": "2",
        "team": "ARS",
        "position": "MID",
        "player_id": "7",
        "opta_code": "p7",
        "player": "Bob Smith",
        "price": "55",
        "selected": "125",
        "transfers_in": "30",
        "transfers_out": "10",
        "transfers_balance": "20",
        "news": "",
        "chance_of_playing_next_round": "",
        "return_gameweek": "",
    }


def test_each_day_is_added_to_the_file(saved):
    saved(FakeFetcher(), day="2026-01-05")
    rows = saved(FakeFetcher(), day="2026-01-06")
    assert [row["timestamp"][:10] for row in rows] == ["2026-01-05", "2026-01-06"]


def test_file_matches_packaged_file_and_can_be_loaded(saved):
    """The job adds to the packaged file, so must have the same columns."""
    saved(FakeFetcher())
    with data_file("player_attributes_history_2526.csv").open() as packaged:
        assert saved.path.read_text().splitlines()[0] == next(packaged).strip()
    assert _read_history_csv(saved.path)["opta_code"].tolist() == ["p7"]


@pytest.mark.parametrize(
    ("chance", "expected"), [(0, "3"), (50, "3"), (75, ""), (None, "")]
)
def test_return_gameweek_only_saved_if_unlikely_to_play(
    saved, monkeypatch, chance, expected
):
    monkeypatch.setattr(
        attributes, "parse_return_date", lambda _news: datetime(2026, 1, 16)
    )
    fetcher = FakeFetcher()
    fetcher.players[7].update(
        news="Expected back 16 Jan", chance_of_playing_next_round=chance
    )
    (row,) = saved(fetcher)
    assert row["return_gameweek"] == expected


def test_return_date_that_cannot_be_parsed_is_left_blank(saved):
    fetcher = FakeFetcher()
    fetcher.players[7].update(
        news="Expected back 99 Foo", chance_of_playing_next_round=0
    )
    (row,) = saved(fetcher)
    assert row["news"] == "Expected back 99 Foo"
    assert row["return_gameweek"] == ""


@pytest.mark.parametrize(
    ("team", "return_date", "expected"),
    [
        ("ARS", "2026-01-01", 1),
        ("ARS", "2026-01-03", 1),
        ("ARS", "2026-01-04", 2),
        # between the two matches of a double gameweek
        ("ARS", "2026-01-12", 2),
        ("ARS", "2026-01-15", 3),
        # no match in gameweek 2
        ("LIV", "2026-01-05", 3),
    ],
)
def test_return_gameweek_matches_database_query(
    saved, monkeypatch, empty_db, team, return_date, expected
):
    """The database has the same query, which is used when filling the tables."""
    for gameweek, kickoff, home, away in [*FIXTURES, NO_GAMEWEEK, NO_DATE]:
        empty_db.add(
            Fixture(
                date=kickoff,
                gameweek=gameweek,
                home_team=TEAMS[home],
                away_team=TEAMS[away],
                season=CURRENT_SEASON,
                tag="test",
            )
        )
    empty_db.commit()
    day = parse_date(return_date)
    assert get_return_gameweek_by_date(day, team, dbsession=empty_db) == expected

    monkeypatch.setattr(
        attributes, "parse_return_date", lambda _: datetime.fromisoformat(return_date)
    )
    fetcher = FakeFetcher()
    team_id = next(i for i, name in TEAMS.items() if name == team)
    fetcher.players[7].update(team=team_id, chance_of_playing_next_round=0)
    (row,) = saved(fetcher)
    assert row["return_gameweek"] == str(expected)


def test_return_after_last_match_is_left_blank(saved, monkeypatch):
    monkeypatch.setattr(
        attributes, "parse_return_date", lambda _news: datetime(2026, 5, 1)
    )
    fetcher = FakeFetcher()
    fetcher.players[7]["chance_of_playing_next_round"] = 0
    (row,) = saved(fetcher)
    assert row["return_gameweek"] == ""


@pytest.mark.parametrize("active", [True, False])
def test_nothing_is_saved_unless_season_is_active(monkeypatch, active):
    calls = []
    monkeypatch.setattr(attributes, "get_fetcher", FakeFetcher)
    monkeypatch.setattr(attributes, "season_is_active", lambda *_: active)
    monkeypatch.setattr(
        attributes, "save_attributes_from_api", lambda *args: calls.append(args)
    )
    save_attributes()
    assert len(calls) == active
