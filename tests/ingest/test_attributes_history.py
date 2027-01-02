"""
Reading the daily attributes history.

The file has one row per player per day. For each gameweek, we use the row from the day
of its first match.
"""

import datetime

import pandas as pd
import pytest

from airsenal.db.models import Player
from airsenal.game.season import CURRENT_SEASON
from airsenal.ingest import attributes_history, daily_history
from airsenal.ingest.attributes_history import (
    ATTRIBUTES_HISTORY_FIRST_SEASON,
    Availability,
    filter_attributes_for_player,
    get_availability_by_gameweek,
    get_availability_on_date,
    has_attributes_history,
    load_attributes_history,
)
from airsenal.remote.errors import RemoteHTTPError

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


class TestLoading:
    """The history is either downloaded, or in the packaged file."""

    HEADER = ",".join(attributes_history.ATTRIBUTES_HISTORY_COLUMNS)

    @pytest.fixture(autouse=True)
    def _clear_cache(self):
        load_attributes_history.cache_clear()
        yield
        load_attributes_history.cache_clear()

    @pytest.fixture
    def sources(self, monkeypatch, tmp_path):
        """Set which sources have a file. The player's name is the source."""

        def write(path, source):
            row = f"2025-09-13T09:00:00,1,p1,{source},,,"
            path.write_text(f"{self.HEADER}\n{row}\n")

        def setup(season, packaged, downloadable):
            def download(url, dest):
                assert season in url
                if not downloadable:
                    msg = "not found"
                    raise RemoteHTTPError(msg, 404)
                write(dest, "downloaded")

            if packaged:
                path = tmp_path / f"player_attributes_history_{season}.csv"
                write(path, "packaged")
            monkeypatch.setattr(
                daily_history, "data_file", lambda name: tmp_path / name
            )
            monkeypatch.setattr(daily_history, "download_with_resume", download)

        return setup

    @pytest.mark.parametrize(
        ("season", "packaged", "downloadable", "expected"),
        [
            # updated every day, so the packaged file is probably old
            (CURRENT_SEASON, True, True, "downloaded"),
            (CURRENT_SEASON, True, False, "packaged"),
            # never changes
            ("2526", True, True, "packaged"),
            ("2526", False, True, "downloaded"),
        ],
    )
    def test_best_source_is_used(
        self, sources, season, packaged, downloadable, expected
    ):
        sources(season, packaged, downloadable)
        history = load_attributes_history(season)
        assert history["player"].tolist() == [expected]
        assert history["day"].tolist() == [datetime.date(2025, 9, 13)]

    def test_none_if_no_source_has_it(self, sources, caplog):
        sources("2526", packaged=False, downloadable=False)
        assert load_attributes_history("2526") is None
        assert "Could not load" in caplog.text


def test_filter_for_player():
    """Names can be the same or change, so are only used without an Opta code."""
    day = datetime.date(2025, 9, 13)
    frame = _history(
        [
            (day, "p1", "Robert", "a", None, None),
            (day, "p2", "Bob", "b", None, None),
        ]
    )
    with_code = filter_attributes_for_player(_player(), frame)
    assert with_code["news"].tolist() == ["a"]
    without_code = filter_attributes_for_player(_player(opta_code=None), frame)
    assert without_code["news"].tolist() == ["b"]


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        (13, ("Knee injury", 25)),
        # no news
        (14, (None, None)),
        # two rows, so we don't know which is right
        (15, (None, None)),
        # before the start of the history
        (1, (None, None)),
    ],
)
def test_availability_on_date(day, expected):
    frame = _history(
        [
            (datetime.date(2025, 9, d), "p1", "Bob", news, chance, None)
            for d, news, chance in [
                (13, "Knee injury", 25),
                (14, None, None),
                (15, "Knee injury", 25),
                (15, "Knee injury", 50),
            ]
        ]
    )
    date = datetime.date(2025, 9, day)
    assert get_availability_on_date(date, _player(), frame) == expected
