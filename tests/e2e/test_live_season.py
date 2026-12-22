"""
Updating the database during a season.

Uses `FakeFPL` instead of the real API, to test what happens as gameweeks are played.
"""

import pytest
from sqlalchemy import func, select

from airsenal.core.caching import clear_query_caches
from airsenal.db import session as db_session
from airsenal.db.models import (
    Fixture,
    Player,
    PlayerAttributes,
    PlayerMapping,
    PlayerScore,
    Result,
    Transaction,
)
from airsenal.db.session import configure_database, session_scope
from airsenal.entry.history import get_squad_from_transactions
from airsenal.game.enums import Position
from airsenal.game.season import CURRENT_SEASON
from airsenal.ingest import player_attributes, player_scores
from airsenal.ingest.init_db import fill_database
from airsenal.ingest.update import update_database
from airsenal.remote import fpl_api, fpl_http
from airsenal.remote.fpl_api import FPLDataFetcher
from tests.e2e.fake_fpl import N_TEAMS, TEAM_ID, FakeFPL


class Season:
    """A fake API, and a database that is kept up to date from it."""

    def __init__(self, monkeypatch, **kwargs):
        self.fpl = FakeFPL(**kwargs)
        self.monkeypatch = monkeypatch
        self.start_run()
        with session_scope() as session:
            assert fill_database(TEAM_ID, [CURRENT_SEASON], session)

    def start_run(self, logged_in=True):
        """Clear the caches, as they are only kept until a command finishes."""
        fetcher = FPLDataFetcher(TEAM_ID, auth=self.fpl.new_auth(logged_in))
        self.monkeypatch.setattr(fpl_api, "_fetcher_for", lambda _team_id: fetcher)
        clear_query_caches()

    def update(self):
        self.start_run()
        update_database(CURRENT_SEASON, True, TEAM_ID)


@pytest.fixture
def start_season(monkeypatch, tmp_path):
    """A function that creates a `Season`, with its own database."""
    monkeypatch.setattr(fpl_http.time, "sleep", lambda _seconds: None)
    # this is downloaded from GitHub, and has none of the fake players
    for module in (player_attributes, player_scores):
        monkeypatch.setattr(module, "load_attributes_history", lambda _season: None)
    previous = db_session._db.connection_string
    configure_database(f"sqlite:///{tmp_path / 'season.db'}")
    yield lambda **kwargs: Season(monkeypatch, **kwargs)
    configure_database(previous)


def count(model, *where):
    with session_scope() as session:
        return session.scalar(select(func.count()).select_from(model).where(*where))


def player_with_api_id(session, api_id):
    return session.scalars(select(Player).where(Player.fpl_api_id == api_id)).one()


def squad_api_ids(gameweek):
    """The squad going into a gameweek, from the transactions in the database."""
    with session_scope() as session:
        squad = get_squad_from_transactions(
            gameweek, fpl_team_id=TEAM_ID, dbsession=session
        )
        return {session.get(Player, p.player_id).fpl_api_id for p in squad.players}


# ------------------------------------------------------------------- updating


def test_update_adds_each_gameweek(start_season):
    season = start_season()
    n_players = len(season.fpl.elements)
    assert count(Player) == n_players
    assert count(Result) == count(PlayerScore) == count(Transaction) == 0

    for n_played in (1, 2):
        season.fpl.play_gameweek()
        season.update()
        assert count(Result) == n_played * N_TEAMS / 2
        assert count(PlayerScore) == n_played * n_players
    assert count(Fixture) == N_TEAMS * (N_TEAMS - 1)
    assert squad_api_ids(3) == set(season.fpl.squad)


def test_updating_twice_changes_nothing(start_season):
    season = start_season(next_gameweek=3)
    season.update()
    models = (Player, PlayerAttributes, Fixture, Result, PlayerScore, Transaction)
    before = [count(m) for m in models]

    season.update()

    assert [count(m) for m in models] == before


def test_transfers_are_recorded(start_season):
    season = start_season(next_gameweek=2)
    sold = season.fpl.squad[3]
    season.fpl.make_transfer(sold, season.fpl.substitute_for(sold))
    season.fpl.play_gameweek()

    season.update()

    assert count(Transaction) == 15 + 2
    assert squad_api_ids(3) == set(season.fpl.squad)
    assert sold not in squad_api_ids(3)


def test_entry_that_starts_mid_season(start_season):
    season = start_season(next_gameweek=5, entry_start=3)

    season.update()

    with session_scope() as session:
        gameweeks = set(session.scalars(select(Transaction.gameweek)))
    assert gameweeks == {3}
    assert squad_api_ids(5) == set(season.fpl.squad)


# ---------------------------------------------------------------- new players


def test_new_player_with_alternative_names(start_season):
    """Their id is needed to save their other names, so must be created first."""
    season = start_season(next_gameweek=2)
    api_id = season.fpl.add_player("Diogo", "Dalot Teixeira", 1, Position.DEF)

    season.update()

    with session_scope() as session:
        player = player_with_api_id(session, api_id)
        names = session.scalars(
            select(PlayerMapping.alt_name).where(
                PlayerMapping.player_id == player.player_id
            )
        ).all()
        assert "Diogo Dalot" in names
        assert player.display_name == "Dalot Teixeira"
        assert player.opta_code == f"fake{api_id}"
        assert player.attributes


@pytest.mark.parametrize("known_opta_code", [True, False])
def test_new_player_with_same_name_as_another(start_season, known_opta_code):
    season = start_season(next_gameweek=2)
    old_id = season.fpl.squad[0]
    old = season.fpl.elements[old_id]
    if not known_opta_code:
        with session_scope() as session:
            player_with_api_id(session, old_id).opta_code = None
    new_id = season.fpl.add_player(
        old["first_name"], old["second_name"], 5, Position.FWD
    )

    season.update()

    with session_scope() as session:
        old_player = player_with_api_id(session, old_id)
        new_player = player_with_api_id(session, new_id)
        assert old_player.player_id != new_player.player_id
        assert old_player.opta_code == old["opta_code"]


def test_player_from_past_season_returns(start_season):
    """They keep their record, and can still be found by the name it had before."""
    season = start_season(next_gameweek=2)
    with session_scope() as session:
        session.add(Player(name="Old Name", opta_code="returning"))
    api_id = season.fpl.add_player(
        "New", "Name", 1, Position.MID, opta_code="returning"
    )

    season.update()

    with session_scope() as session:
        player = session.scalars(
            select(Player).where(Player.opta_code == "returning")
        ).one()
        assert (player.fpl_api_id, player.name) == (api_id, "New Name")
        assert session.scalars(
            select(PlayerMapping.player_id).where(PlayerMapping.alt_name == "Old Name")
        ).all() == [player.player_id]


def test_new_player_added_when_another_is_removed(start_season):
    """The API has as many players as before, but not the same ones."""
    season = start_season(next_gameweek=2)
    del season.fpl.elements[max(season.fpl.elements)]
    api_id = season.fpl.add_player("Late", "Signing", 1, Position.MID)
    # not the id of the player who was removed
    season.fpl.elements[api_id + 1] = {
        **season.fpl.elements.pop(api_id),
        "id": api_id + 1,
    }

    season.update()

    with session_scope() as session:
        assert player_with_api_id(session, api_id + 1).name == "Late Signing"
