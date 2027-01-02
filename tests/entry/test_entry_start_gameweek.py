"""`get_entry_start_gameweek` treats different remote errors differently."""

import pytest

from airsenal.entry import state
from airsenal.remote.errors import RemoteConnectionError, RemoteHTTPError


def test_tries_next_gameweek_if_missing(monkeypatch):
    # The API gives a 404 error for gameweeks 1-3, then has picks for 4.
    monkeypatch.setattr(state, "next_gameweek", lambda *a, **k: 10)

    def picks(gameweek, fpl_team_id=None, fetcher=None):
        if gameweek < 4:
            msg = f"no picks for gw {gameweek}"
            raise RemoteHTTPError(msg, 404)
        return ["a player"]

    monkeypatch.setattr(state, "get_players_for_gameweek", picks)
    assert state.get_entry_start_gameweek(123, fetcher=object()) == 4


def test_returns_gameweek_one_if_connection_fails(monkeypatch):
    monkeypatch.setattr(state, "next_gameweek", lambda *a, **k: 10)

    def unreachable(gameweek, fpl_team_id=None, fetcher=None):
        msg = "down"
        raise RemoteConnectionError(msg)

    monkeypatch.setattr(state, "get_players_for_gameweek", unreachable)
    assert state.get_entry_start_gameweek(123, fetcher=object()) == 1


def test_stops_after_connection_error(monkeypatch):
    # Don't make a request for every gameweek if the API can't be reached.
    monkeypatch.setattr(state, "next_gameweek", lambda *a, **k: 38)
    calls = []

    def unreachable(gameweek, fpl_team_id=None, fetcher=None):
        calls.append(gameweek)
        msg = "down"
        raise RemoteConnectionError(msg)

    monkeypatch.setattr(state, "get_players_for_gameweek", unreachable)
    state.get_entry_start_gameweek(123, fetcher=object())
    assert calls == [1]


@pytest.mark.parametrize("status_code", [403, 429, 500, 503, None])
def test_other_http_errors_are_raised(monkeypatch, status_code):
    """
    Only a 404 means the entry had not started.

    Otherwise an entry looks new if the API is down, and all its players are replaced.
    """
    monkeypatch.setattr(state, "next_gameweek", lambda *a, **k: 10)

    def unavailable(gameweek, fpl_team_id=None, fetcher=None):
        msg = "unavailable"
        raise RemoteHTTPError(msg, status_code)

    monkeypatch.setattr(state, "get_players_for_gameweek", unavailable)
    with pytest.raises(RemoteHTTPError):
        state.get_entry_start_gameweek(123, fetcher=object())
