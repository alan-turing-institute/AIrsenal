"""Tests for finding which chips an entry has left."""

from airsenal.entry.chips import available_chips
from airsenal.game.enums import Chip
from tests.fake_chips import ChipFetcher

ALL_CHIPS = frozenset(Chip)


def test_available_chips_from_api():
    available = available_chips(
        5, season="2526", fetcher=ChipFetcher(["freehit", "3xc"])
    )
    assert available == {Chip.FREE_HIT, Chip.TRIPLE_CAPTAIN}


def test_unknown_chip_is_ignored():
    """A new type of chip must not stop every run from working."""
    fetcher = ChipFetcher(["mystery", "wildcard"])
    available = available_chips(5, season="2526", fetcher=fetcher)
    assert available == {Chip.WILDCARD}


def test_available_chips_without_login():
    """The chips already played are in the entry's public history."""
    history = [{"event": 3, "name": "wildcard"}, {"event": 10, "name": "bboost"}]
    fetcher = ChipFetcher(history=history, logged_in=False)

    assert available_chips(12, season="2526", fetcher=fetcher) == {
        Chip.FREE_HIT,
        Chip.TRIPLE_CAPTAIN,
    }
    assert available_chips(20, season="2526", fetcher=fetcher) == ALL_CHIPS


def test_no_chips_available_if_api_is_down():
    """Don't suggest a chip that might have been used."""
    fetcher = ChipFetcher(logged_in=False)
    available = available_chips(5, season="2526", fetcher=fetcher)
    assert available == frozenset()


def test_available_chips_from_chips_played():
    played = ((3, Chip.WILDCARD), (10, Chip.BENCH_BOOST))

    assert available_chips(12, season="2526", chips_played=played) == {
        Chip.FREE_HIT,
        Chip.TRIPLE_CAPTAIN,
    }
    # there is a new set of chips for the second half
    assert available_chips(20, season="2526", chips_played=played) == ALL_CHIPS
