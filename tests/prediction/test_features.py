"""Tests for the dataframe used to fit the player models."""

from sqlalchemy import select

from airsenal.db.models import Fixture, Result
from airsenal.prediction.features import (
    PLAYER_HISTORY_COLUMNS,
    blank_player_row,
    get_player_history_df,
)
from tests.conftest import past_data_session_scope


def test_get_player_history_df():
    """Only gameweeks up to the given one are included."""
    with past_data_session_scope() as ts:
        df = get_player_history_df(season="1819", gameweek=12, dbsession=ts)
        assert len(df) > 0
        result_ids = df.match_id.unique()
        for result_id in result_ids:
            if result_id == 0:
                continue
            result = ts.scalars(
                select(Result).where(Result.result_id == int(result_id)).limit(1)
            )
            result_row = result.first()
            assert result_row is not None
            fixture_id = result_row.fixture_id
            fixture = ts.scalars(
                select(Fixture).where(Fixture.fixture_id == fixture_id).limit(1)
            ).first()
            assert fixture is not None
            assert fixture.season in ["1718", "1819"]
            if fixture.season == "1819":
                assert fixture.gameweek is not None
                assert fixture.gameweek < 12


def test_a_padding_row_covers_every_column():
    """
    Any columns missing from a padding row would be `nan` in the dataframe.

    `blank_player_row` uses `PLAYER_HISTORY_COLUMNS`, so includes any new columns.
    """
    row = blank_player_row(player_id=7, player_name="A Player")
    assert set(row) == set(PLAYER_HISTORY_COLUMNS)


def test_a_padding_row_cannot_be_mistaken_for_a_performance():
    """
    Padding rows are zero for everything except the player's details.

    `get_empirical_bayes_estimates` removes rows where `match_id` is zero, and models
    fitted to expected goals remove those where `team_expected_goals` is zero.
    """
    row = blank_player_row(player_id=7, player_name="A Player")
    assert (row["player_id"], row["player_name"]) == (7, "A Player")
    assert row["match_id"] == 0
    assert row["team_expected_goals"] == 0
    assert row["minutes"] == 0


def test_the_frame_has_the_columns_it_says_it_has():
    """The columns should always be in the same order."""
    with past_data_session_scope() as ts:
        df = get_player_history_df(season="1819", gameweek=12, dbsession=ts)
        assert list(df.columns) == list(PLAYER_HISTORY_COLUMNS)
