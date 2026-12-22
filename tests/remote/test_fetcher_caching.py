"""Tests for which responses are cached by FPLDataFetcher."""

from airsenal.remote import fpl_api
from airsenal.remote.fpl_api import FPLDataFetcher, get_fetcher

OWN_TEAM = 111
OTHER_TEAM = 222


class CountingFetcher(FPLDataFetcher):
    """Counts requests instead of making them."""

    def __init__(self, fpl_team_id=None):
        super().__init__(fpl_team_id=fpl_team_id)
        self.urls: list[str] = []

    def _get(self, url, err_msg=None):  # noqa: ARG002
        self.urls.append(url)
        return {"url": url}


def test_own_team_data_is_cached():
    """A second request for the same gameweek uses the cache."""
    fetcher = CountingFetcher(fpl_team_id=OWN_TEAM)

    first = fetcher.get_fpl_team_data(3)
    second = fetcher.get_fpl_team_data(3)

    assert first == second
    assert len(fetcher.urls) == 1


def test_other_team_data_is_separate():
    fetcher = CountingFetcher(fpl_team_id=OWN_TEAM)

    other = fetcher.get_fpl_team_data(3, fpl_team_id=OTHER_TEAM)
    own = fetcher.get_fpl_team_data(3)

    assert other != own
    assert str(OTHER_TEAM) in other["url"]
    assert str(OWN_TEAM) in own["url"]


def test_other_team_history_is_separate():
    """Getting another team's history doesn't change our own cached history."""
    fetcher = CountingFetcher(fpl_team_id=OWN_TEAM)

    other = fetcher.get_fpl_team_history_data(OTHER_TEAM)
    own = fetcher.get_fpl_team_history_data()

    assert str(OTHER_TEAM) in other["url"]
    assert str(OWN_TEAM) in own["url"]
    assert fetcher.get_fpl_team_history_data() == own


def test_default_team_always_uses_same_fetcher(monkeypatch):
    """
    The same fetcher is used for each way of asking for the default team.

    `functools.cache` alone would create different fetchers for `get_fetcher()`,
    `get_fetcher(None)`, `get_fetcher(fpl_team_id=None)` and the default team's id.
    """
    monkeypatch.setattr(fpl_api, "FPL_TEAM_ID", OWN_TEAM)
    fpl_api._fetcher_for.cache_clear()

    fetchers = {
        id(get_fetcher()),
        id(get_fetcher(None)),
        id(get_fetcher(fpl_team_id=None)),
        id(get_fetcher(OWN_TEAM)),
    }
    assert len(fetchers) == 1
    assert id(get_fetcher(OTHER_TEAM)) not in fetchers

    fpl_api._fetcher_for.cache_clear()
