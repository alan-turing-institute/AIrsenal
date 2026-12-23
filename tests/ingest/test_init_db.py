"""Tests for creating the database, with the functions that fill each table replaced."""

from contextlib import nullcontext

import pytest

from airsenal.db.models import Team
from airsenal.game.season import CURRENT_SEASON, get_past_seasons
from airsenal.ingest import init_db

TABLES = [
    "make_team_table",
    "make_fixture_table",
    "make_result_table",
    "make_fifa_ratings_table",
    "make_player_table",
    "make_attributes_table",
    "make_playerscore_table",
]


@pytest.fixture
def filled(monkeypatch, empty_db):
    """The functions that were run, and the seasons or team each was given."""
    calls = []

    def fake(name, argument):
        def fill(*args, **kwargs):
            calls.append((name, kwargs[argument] if argument else args[0]))
            if name == "make_team_table":
                empty_db.add(
                    Team(name="ARS", full_name="Arsenal", season="2425", team_id=1)
                )
                empty_db.commit()

        return fill

    for name in TABLES:
        monkeypatch.setattr(init_db, name, fake(name, "seasons"))
    monkeypatch.setattr(
        init_db, "fill_player_risks_from_api", fake("fill_player_risks_from_api", None)
    )
    monkeypatch.setattr(
        init_db,
        "fill_player_risks_for_past_season",
        fake("fill_player_risks_for_past_season", None),
    )
    monkeypatch.setattr(
        init_db,
        "record_initial_squad_transactions",
        fake("record_initial_squad_transactions", "fpl_team_id"),
    )
    monkeypatch.setattr(init_db, "session_scope", lambda: nullcontext(empty_db))
    monkeypatch.setattr(init_db, "clean_database", lambda: calls.append("clean"))
    return calls


def test_every_table_is_filled(filled):
    init_db.create_database(42, clean=False, n_previous_seasons=2)

    seasons = [CURRENT_SEASON, *get_past_seasons(2)]
    assert filled == [
        *[(name, seasons) for name in TABLES],
        *[("fill_player_risks_for_past_season", s) for s in get_past_seasons(2)],
        ("fill_player_risks_from_api", CURRENT_SEASON),
        ("record_initial_squad_transactions", 42),
    ]


def test_past_seasons_do_not_use_the_api(filled):
    """The API only has your squad and player risks for the current season."""
    init_db.create_database(
        None, clean=False, n_previous_seasons=2, include_current_season=False
    )
    assert filled == [
        *[(name, get_past_seasons(2)) for name in TABLES],
        *[("fill_player_risks_for_past_season", s) for s in get_past_seasons(2)],
    ]


def test_database_with_data_is_not_changed(filled, empty_db, caplog):
    init_db.create_database(42, clean=False, n_previous_seasons=2)
    filled.clear()

    with caplog.at_level("INFO"):
        init_db.create_database(42, clean=False, n_previous_seasons=2)
    assert filled == []
    assert "already exists" in caplog.text


@pytest.mark.parametrize("clean", [True, False])
def test_database_is_only_deleted_if_asked(filled, empty_db, clean):
    assert init_db.check_clean_db(clean, empty_db) is True
    assert filled == (["clean"] if clean else [])


def test_current_season_needs_a_team_id(filled, empty_db):
    with pytest.raises(ValueError, match="FPL team ID"):
        init_db.fill_database(None, [CURRENT_SEASON], empty_db)
