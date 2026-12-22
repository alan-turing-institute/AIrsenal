"""
Reading the daily attributes history.

The file has one row per player per day. For each gameweek, we use the row from the day
of its first match.
"""

import datetime

import pandas as pd
import pytest

from airsenal.db.models import Player
from airsenal.ingest.attributes_history import (
    ATTRIBUTES_HISTORY_FIRST_SEASON,
    Availability,
    get_availability_by_gameweek,
    has_attributes_history,
    load_attributes_history,
)

GAMEWEEK_DATES = {
    1: datetime.date(2025, 9, 13),
    2: datetime.date(2025, 9, 20),
}


def _player(player_id=1, name="Bob", opta_code="p1"):
    player = Player()
    player.player_id = player_id
    player.name = name
    player.opta_code = opta_code
    return player


def _history(rows):
    """A history dataframe with the columns that are used."""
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
    # pandas uses float64 for integer columns with blanks, as in the real file
    frame["chance_of_playing_next_round"] = frame[
        "chance_of_playing_next_round"
    ].astype("float64")
    frame["return_gameweek"] = frame["return_gameweek"].astype("float64")
    return frame


def test_uses_row_from_first_day_of_gameweek():
    """The data for each day is from before that day's matches."""
    frame = _history(
        [
            (datetime.date(2025, 9, 12), "p1", "Bob", "Knee injury", 0, 3),
            (GAMEWEEK_DATES[1], "p1", "Bob", "Knock", 25, None),
            (datetime.date(2025, 9, 14), "p1", "Bob", "Fine now", 100, None),
        ]
    )

    index = get_availability_by_gameweek(frame, GAMEWEEK_DATES)

    assert index.get(_player(), 1) == Availability(
        news="Knock", chance_of_playing_next_round=25, return_gameweek=None
    )


def test_missing_gameweek_returns_none():
    """The daily data starts partway through 25/26, and has a few days missing."""
    frame = _history([(GAMEWEEK_DATES[1], "p1", "Bob", None, 0, 3)])

    index = get_availability_by_gameweek(frame, GAMEWEEK_DATES)

    assert index.get(_player(), 2) is None


def test_missing_player_returns_none():
    frame = _history([(GAMEWEEK_DATES[1], "p2", "Alice", None, 0, 3)])

    index = get_availability_by_gameweek(frame, GAMEWEEK_DATES)

    assert index.get(_player(), 1) is None


def test_blank_values_are_none():
    """
    Blanks are NaN in the dataframe, but should be None in the database.

    Integer columns with blanks are also converted back from floats.
    """
    frame = _history([(GAMEWEEK_DATES[1], "p1", "Bob", None, None, None)])

    found = get_availability_by_gameweek(frame, GAMEWEEK_DATES).get(_player(), 1)

    assert found == Availability(
        news=None, chance_of_playing_next_round=None, return_gameweek=None
    )


def test_chance_of_playing_is_int():
    frame = _history([(GAMEWEEK_DATES[1], "p1", "Bob", "Knock", 50, 2)])

    found = get_availability_by_gameweek(frame, GAMEWEEK_DATES).get(_player(), 1)

    assert isinstance(found.chance_of_playing_next_round, int)
    assert isinstance(found.return_gameweek, int)


def test_player_without_opta_code_is_matched_by_name():
    """As in `filter_attributes_for_player`."""
    frame = _history([(GAMEWEEK_DATES[1], "p9", "Bob", "Knock", 0, None)])

    index = get_availability_by_gameweek(frame, GAMEWEEK_DATES)

    assert index.get(_player(opta_code=None), 1) is not None
    # the opta code is used if there is one, and this one doesn't match
    assert index.get(_player(), 1) is None


def test_long_news_is_truncated():
    frame = _history([(GAMEWEEK_DATES[1], "p1", "Bob", "x" * 150, 0, None)])

    found = get_availability_by_gameweek(frame, GAMEWEEK_DATES).get(_player(), 1)

    assert len(found.news) == 100


@pytest.mark.parametrize(
    ("season", "expected"), [("2425", False), ("2526", True), ("2627", True)]
)
def test_has_attributes_history(season, expected):
    assert has_attributes_history(season) is expected


def test_load_attributes_history_before_first_season():
    assert load_attributes_history("2425") is None
    assert ATTRIBUTES_HISTORY_FIRST_SEASON == "2526"
