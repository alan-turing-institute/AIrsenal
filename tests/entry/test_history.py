"""
Tests for saving an entry's transfers to the database.

`update_squad` must use the chips played by the given entry, as they are used to set
`Transaction.free_hit` and `Transaction.counts_as_transfer`. If these are wrong then
`get_squad_from_transactions` and `get_free_transfers` will also be wrong.
"""

import pytest

from airsenal.entry import history
from airsenal.game.enums import Chip

OTHER_ENTRY = 4321
GAMEWEEK = 7


class _Fetcher:
    """Returns the same transfer for every entry."""

    FPL_TEAM_ID = 1111

    def get_fpl_transfer_data(self, fpl_team_id):  # noqa: ARG002
        return [
            {
                "event": GAMEWEEK,
                "element_out": 10,
                "element_out_cost": 55,
                "element_in": 20,
                "element_in_cost": 60,
                "time": "2026-01-01T00:00:00Z",
            }
        ]


class _Player:
    def __init__(self, player_id):
        self.player_id = player_id


@pytest.fixture
def asked_about(monkeypatch, request):
    """The fpl_team_ids used to look up which chip was played, in order."""
    asked = []
    chip = getattr(request, "param", None)

    def record(gameweek, fpl_team_id=None, fetcher=None):
        asked.append(fpl_team_id)
        return chip

    monkeypatch.setattr(history, "chip_used_in_gameweek", record)
    monkeypatch.setattr(history, "get_fetcher", lambda *a, **k: _Fetcher())
    monkeypatch.setattr(
        history, "require_player_from_api_id", lambda api_id, **k: _Player(api_id)
    )
    monkeypatch.setattr(history, "transaction_exists", lambda *a, **k: False)
    # The entry already has transactions, so its initial squad isn't added.
    monkeypatch.setattr(
        history,
        "record_initial_squad_transactions",
        lambda **k: pytest.fail("should not be reached"),
    )
    return asked


class _Session:
    def scalars(self, *args, **kwargs):
        return self

    def first(self):
        return "an existing transaction"

    def commit(self):
        pass


@pytest.fixture
def recorded(monkeypatch):
    """The keyword arguments of every add_transaction call."""
    calls = []

    def record(*args, **kwargs):
        calls.append(kwargs)

    monkeypatch.setattr(history, "add_transaction", record)
    monkeypatch.setattr(history, "get_session", _Session)
    return calls


def test_chip_played_is_for_given_entry(asked_about, recorded):
    history.update_squad(fpl_team_id=OTHER_ENTRY, dbsession=_Session())

    assert asked_about == [OTHER_ENTRY]


@pytest.mark.parametrize(
    ("asked_about", "counts", "free_hit"),
    [
        (None, 1, 0),
        (Chip.WILDCARD, 0, 0),
        (Chip.FREE_HIT, 0, 1),
        # Transfers use free transfers as normal with bench boost and triple captain.
        (Chip.BENCH_BOOST, 1, 0),
        (Chip.TRIPLE_CAPTAIN, 1, 0),
    ],
    indirect=["asked_about"],
)
def test_transfers_not_counted_on_wildcard_or_free_hit(
    asked_about, recorded, counts, free_hit
):
    """
    `counts_as_transfer` is zero for transfers made on a wildcard or free hit.

    `get_free_transfers` uses it to calculate the number of free transfers for the next
    gameweek.
    """
    history.update_squad(fpl_team_id=OTHER_ENTRY, dbsession=_Session())

    assert [call["counts_as_transfer"] for call in recorded] == [counts, counts]
    assert [call["free_hit"] for call in recorded] == [free_hit, free_hit]
