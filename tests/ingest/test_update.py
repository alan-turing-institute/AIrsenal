"""
Only the current season can be updated.

`update_tables` gets its data from the FPL API, which only has the current season.
"""

import pytest
from typer.testing import CliRunner

from airsenal.cli.main import app
from airsenal.game.season import CURRENT_SEASON
from airsenal.ingest.update import update_tables


def test_updating_past_season_raises():
    """
    Otherwise this season's data would be saved as if it was from a past season.

    This would affect the data used to fit the models and run replays.
    """
    with pytest.raises(ValueError, match="current season"):
        update_tables("2223", True, 123, None)


def test_past_season_error_suggests_db_create():
    with pytest.raises(ValueError, match="airsenal db create"):
        update_tables("2223", True, 123, None)


def test_db_update_has_no_season_option():
    """There is no season option, as it can only be the current one."""
    result = CliRunner().invoke(app, ["db", "update", "--help"])

    assert result.exit_code == 0
    assert "--season" not in result.stdout
    assert "--attributes" in result.stdout


def test_db_update_with_season_fails():
    result = CliRunner().invoke(app, ["db", "update", "--season", "2223"])

    assert result.exit_code != 0


def test_updating_current_season(monkeypatch):
    """The current season can be updated."""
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
            f"airsenal.ingest.update.{name}",
            lambda *a, _name=name, _result=result, **k: ran.append(_name) or _result,
        )

    update_tables(CURRENT_SEASON, True, 123, None)
    assert "update_results" in ran
