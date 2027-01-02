"""Tests for getting selling prices from the FPL API."""

import logging
from types import SimpleNamespace

import pytest

from airsenal.entry import pricing
from airsenal.entry.pricing import (
    entry_sell_price,
    selling_price_from_api,
    set_selling_prices,
)
from airsenal.game.season import CURRENT_SEASON
from airsenal.remote.errors import RemoteError


class _Recorder(logging.Handler):
    """Collect log records rather than printing them."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def pricing_logs():
    """All the log records from pricing.py."""
    logger = logging.getLogger("airsenal.entry.pricing")
    handler = _Recorder()
    original_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        yield handler.records
    finally:
        logger.removeHandler(handler)
        logger.setLevel(original_level)


class FakeFetcher:
    """A fake FPLDataFetcher that returns the given picks."""

    def __init__(self, picks=None, error=None):
        self.picks = picks if picks is not None else {}
        self.error = error

    def get_current_picks(self, fpl_team_id=None):  # noqa: ARG002
        if self.error is not None:
            raise self.error
        return self.picks


def test_selling_price_from_api_picks(pricing_logs):
    fetcher = FakeFetcher(picks={7: {"element": 7, "selling_price": 62}})

    assert selling_price_from_api(7, "Owned Player", fetcher=fetcher) == 62
    assert pricing_logs == []


def test_no_selling_price_for_player_not_in_squad(pricing_logs):
    """
    There is no selling price or warning for players the entry doesn't have.

    The optimizer calculates prices for squads that are different to the entry's current
    one, such as on a wildcard. So this is expected, and the price is None.
    """
    fetcher = FakeFetcher(picks={7: {"element": 7, "selling_price": 62}})

    assert selling_price_from_api(999, "Unowned Player", fetcher=fetcher) is None
    assert [record.levelno for record in pricing_logs] == [logging.DEBUG]


def test_selling_price_warns_if_api_fails(pricing_logs):
    """There is a warning if the selling price couldn't be checked."""
    fetcher = FakeFetcher(error=RuntimeError("not logged in"))

    assert selling_price_from_api(7, "Owned Player", fetcher=fetcher) is None
    assert [record.levelno for record in pricing_logs] == [logging.WARNING]


def test_selling_price_warns_if_price_is_missing(pricing_logs):
    fetcher = FakeFetcher(picks={7: {"element": 7}})

    assert selling_price_from_api(7, "Owned Player", fetcher=fetcher) is None
    assert [record.levelno for record in pricing_logs] == [logging.WARNING]


@pytest.mark.parametrize(
    ("picks", "expected"),
    [({7: {"selling_price": 62}}, 62), ({}, 57)],
)
def test_entry_sell_price(monkeypatch, picks, expected):
    """
    Without a selling price, use the player's current price in the API.

    They were bought for 50 and are now worth 65, so half the increase is 7 (rounded
    down).
    """
    monkeypatch.setattr(pricing, "next_gameweek", lambda: 5)
    monkeypatch.setattr(pricing, "get_session", lambda _: None)
    monkeypatch.setattr(
        pricing, "get_player", lambda *a, **k: SimpleNamespace(fpl_api_id=7)
    )
    fetcher = FakeFetcher(picks=picks)
    fetcher.get_player_summary_data = lambda: {7: {"now_cost": 65}}
    player = SimpleNamespace(player_id=1, purchase_price=50)

    price = entry_sell_price(player, season=CURRENT_SEASON, fetcher=fetcher)

    assert price == expected


@pytest.mark.parametrize(
    ("picks", "summary", "expected"),
    [
        # both players' selling prices are in the API
        ({7: {"selling_price": 62}, 8: {"selling_price": 41}}, None, [62, 41]),
        # one is missing, so use half the rise in their current price
        ({7: {"selling_price": 62}}, {8: {"now_cost": 65}}, [62, 57]),
        # no login
        (None, {7: {"now_cost": 48}, 8: {"now_cost": 65}}, [48, 57]),
        # no API, so they are left for the squad to calculate from the database
        (None, None, [None, None]),
    ],
)
def test_set_selling_prices(monkeypatch, picks, summary, expected):
    """Each API request is made once at most, even if it fails."""
    requests = []

    def respond(name, response):
        requests.append(name)
        if response is None:
            raise RemoteError(name)
        return response

    fetcher = SimpleNamespace(
        get_current_picks=lambda _team_id: respond("picks", picks),
        get_player_summary_data=lambda: respond("summary", summary),
    )
    monkeypatch.setattr(
        pricing,
        "get_player",
        lambda player_id, **_: SimpleNamespace(fpl_api_id=player_id),
    )
    players = [
        SimpleNamespace(player_id=api_id, purchase_price=50, selling_price=None)
        for api_id in (7, 8)
    ]
    squad = SimpleNamespace(players=players, season=CURRENT_SEASON)

    set_selling_prices(squad, fpl_team_id=1, fetcher=fetcher)

    assert [p.selling_price for p in players] == expected
    assert len(requests) == len(set(requests))
