"""Tests for getting gameweek data with `FPLDataFetcher`, and logging in."""

import pytest
from curl_cffi import requests

from airsenal.remote.errors import RemoteConnectionError, RemoteError
from airsenal.remote.fpl_api import FPLDataFetcher
from airsenal.remote.fpl_auth import FPLAuth


def _fetcher_with_events(finished: dict[int, bool]) -> FPLDataFetcher:
    """A fetcher with its events already cached, so it doesn't make any requests."""
    fetcher = FPLDataFetcher()
    fetcher.current_event_data = {
        gw: {"is_finished": done, "deadline": ""} for gw, done in finished.items()
    }
    return fetcher


def test_last_finished_gameweek():
    fetcher = _fetcher_with_events({1: True, 2: True, 3: False})
    assert fetcher.get_last_finished_gameweek() == 2


def test_last_finished_gameweek_before_season_starts():
    fetcher = _fetcher_with_events({1: False, 2: False})
    assert fetcher.get_last_finished_gameweek() == 0


def test_last_finished_gameweek_stops_at_first_unfinished():
    # With postponed fixtures a later gameweek can be marked as finished first, so we
    # stop at the first unfinished gameweek rather than using the maximum.
    fetcher = _fetcher_with_events({1: True, 2: False, 3: True, 4: True})
    assert fetcher.get_last_finished_gameweek() == 1


def test_last_finished_gameweek_after_season_ends():
    fetcher = _fetcher_with_events({1: True, 2: True, 3: True})
    assert fetcher.get_last_finished_gameweek() == 3


def _fetcher_with_history(rounds: list[int]) -> FPLDataFetcher:
    """A fetcher with one player, who has played a match in each of `rounds`."""
    fetcher = FPLDataFetcher()
    history = [{"round": r, "total_points": r} for r in rounds]
    fetcher._get = lambda *args, **kwargs: {"history": history}
    return fetcher


def test_region_names_are_cached():
    fetcher = FPLDataFetcher()
    calls = []

    def get(*args, **kwargs):
        calls.append(args)
        return [{"id": 241, "name": "England", "iso_code_short": "EN"}]

    fetcher._get = get
    assert fetcher.get_region_names() == {241: "England"}
    assert fetcher.get_region_names() == {241: "England"}
    assert len(calls) == 1


def test_player_data_for_every_gameweek():
    """
    Every gameweek is returned if none is given, not only the last one.

    This must be a dict, as `fill_attributes_table_from_api` uses `.items()`.
    """
    fetcher = _fetcher_with_history([1, 2, 3])
    assert fetcher.get_gameweek_data_for_player(123) == {
        1: [{"round": 1, "total_points": 1}],
        2: [{"round": 2, "total_points": 2}],
        3: [{"round": 3, "total_points": 3}],
    }


def test_player_data_for_one_gameweek():
    fetcher = _fetcher_with_history([1, 2, 3])
    assert fetcher.get_gameweek_data_for_player(123, 2) == [
        {"round": 2, "total_points": 2}
    ]


def test_player_data_for_double_gameweek():
    """Each gameweek has a list, as a player can have more than one match."""
    fetcher = _fetcher_with_history([1, 2, 2])
    assert fetcher.get_gameweek_data_for_player(123, 2) == [
        {"round": 2, "total_points": 2},
        {"round": 2, "total_points": 2},
    ]


def test_player_data_for_missing_gameweek_is_empty():
    fetcher = _fetcher_with_history([1, 2])
    assert fetcher.get_gameweek_data_for_player(123, 5) == []


class _LoginBoom:
    """A session that can't connect to the login page."""

    def get(self, *args: object, **kwargs: object) -> object:
        msg = "no route to host"
        raise requests.exceptions.ConnectionError(msg)

    def post(self, *args: object, **kwargs: object) -> object:
        msg = "no route to host"
        raise requests.exceptions.ConnectionError(msg)


def test_login_connection_error():
    # `login` doesn't use _get_request, so has to convert curl_cffi errors itself.
    # squad/ and pipeline/ only catch RemoteError, so otherwise an offline run would
    # crash instead of using the database.
    auth = FPLAuth(_LoginBoom())
    auth.FPL_LOGIN = "someone@example.com"
    auth.FPL_PASSWORD = "secret"
    with pytest.raises(RemoteConnectionError):
        auth.login()


def test_fetcher_uses_auth_to_log_in():
    """The fetcher uses its `FPLAuth` to log in."""
    auth = FPLAuth(_LoginBoom())
    auth.FPL_LOGIN = "someone@example.com"
    auth.FPL_PASSWORD = "secret"
    fetcher = FPLDataFetcher(auth=auth)
    assert fetcher.logged_in is False
    with pytest.raises(RemoteConnectionError):
        fetcher.login()


def test_unlimited_transfers_has_no_number_of_free_transfers():
    """So `get_free_transfers` works it out from the entry's history instead."""
    fetcher = FPLDataFetcher(123)
    fetcher.current_squad_data[123] = {"transfers": {"limit": None, "made": 4}}
    with pytest.raises(RemoteError, match="no limit"):
        fetcher.get_num_free_transfers()


def test_post_lineup_sends_payload_unchanged(monkeypatch):
    fetcher = FPLDataFetcher(123)
    posted = []
    monkeypatch.setattr(fetcher, "login", lambda: None)
    monkeypatch.setattr(fetcher, "_post", lambda _url, data, **_k: posted.append(data))
    payload = {"chip": "bboost", "picks": []}
    fetcher.post_lineup(payload)
    assert posted == [payload]
