"""
Tests for updating the database during a season.

Only the current season can be updated, as `update_tables` gets its data from the FPL
API, which only has the current season.
"""

from contextlib import nullcontext

import pytest
from typer.testing import CliRunner

from airsenal.cli.main import app
from airsenal.game.season import CURRENT_SEASON
from airsenal.ingest import update
from airsenal.ingest.update import update_database, update_results, update_tables


def test_updating_past_season_raises():
    """
    Otherwise this season's data would be saved as if it was from a past season.

    This would affect the data used to fit the models and run replays. The error says
    how to fill a past season.
    """
    with pytest.raises(ValueError, match=r"current season.*airsenal db create"):
        update_tables("2223", True, 123, None)


def test_db_update_has_no_season_option():
    """There is no season option, as it can only be the current one."""
    result = CliRunner().invoke(app, ["db", "update", "--help"])

    assert result.exit_code == 0
    assert "--season" not in result.stdout
    assert "--attributes" in result.stdout


@pytest.fixture
def ran(monkeypatch):
    """The steps of an update that were run, without running them."""
    ran = []
    for name, result in (
        ("update_players", 0),
        ("update_attributes", None),
        ("fill_fixtures_from_api", None),
        ("clear_query_caches", None),
        ("update_results", None),
        ("update_transactions", None),
    ):
        monkeypatch.setattr(
            update,
            name,
            lambda *a, _name=name, _result=result, **k: ran.append(_name) or _result,
        )
    return ran


def test_updating_current_season(ran):
    """The cache is cleared before the results, which use the updated fixtures."""
    update_tables(CURRENT_SEASON, True, 123, None)
    assert ran == [
        "update_players",
        "update_attributes",
        "fill_fixtures_from_api",
        "clear_query_caches",
        "update_results",
        "update_transactions",
    ]


@pytest.mark.parametrize(("n_new_players", "updated"), [(0, False), (1, True)])
def test_new_players_always_get_attributes(ran, monkeypatch, n_new_players, updated):
    """Even if attributes aren't being updated, as they would have no price."""
    monkeypatch.setattr(update, "update_players", lambda *_: n_new_players)
    update_tables(CURRENT_SEASON, False, 123, None)
    assert ("update_attributes" in ran) is updated


def test_empty_database_is_not_updated(ran, monkeypatch, empty_db, caplog):
    monkeypatch.setattr(update, "session_scope", lambda: nullcontext(empty_db))
    update_database(CURRENT_SEASON, True, 123)
    assert ran == []
    assert "airsenal db create" in caplog.text


@pytest.fixture
def results_updated(monkeypatch):
    """Run `update_results`, and return the gameweeks each table was filled from."""

    def run(last_results, last_scores, last_finished, gameweek=6):
        filled = {}

        class FakeFetcher:
            def get_last_finished_gameweek(self):
                return last_finished

        for name, value in (
            ("get_fetcher", FakeFetcher()),
            ("next_gameweek", gameweek),
            ("get_last_complete_gameweek_in_db", last_results),
            ("get_last_complete_gameweek_of_player_scores_in_db", last_scores),
        ):
            monkeypatch.setattr(update, name, lambda *_, _v=value, **__: _v)
        for table in ("results", "playerscores"):
            monkeypatch.setattr(
                update,
                f"fill_{table}_from_api",
                lambda _table=table, **kwargs: filled.update(
                    {_table: (kwargs["gameweek_start"], kwargs["gameweek_end"])}
                ),
            )
        update_results(CURRENT_SEASON, None)
        return filled

    return run


@pytest.mark.parametrize(
    ("last_results", "last_scores", "last_finished", "expected"),
    [
        (5, 5, 5, {}),
        (3, 3, 5, {"results": (4, 6), "playerscores": (4, 6)}),
        # the last update stopped before it filled the scores
        (5, 3, 5, {"playerscores": (4, 6)}),
        # nothing in the database yet
        (None, None, 5, {"results": (1, 6), "playerscores": (1, 6)}),
        # the first gameweek hasn't finished
        (None, None, 0, {}),
    ],
)
def test_only_missing_results_are_filled(
    results_updated, last_results, last_scores, last_finished, expected
):
    assert results_updated(last_results, last_scores, last_finished) == expected


def test_no_results_before_season_starts(results_updated):
    assert results_updated(None, None, 5, gameweek=1) == {}


def test_more_results_than_api_raises(results_updated):
    with pytest.raises(RuntimeError, match="more recent results than API"):
        results_updated(6, 5, 5)
