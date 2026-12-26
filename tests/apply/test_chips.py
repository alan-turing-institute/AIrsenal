"""
Tests for choosing the chip to send to the FPL API.

Both requests set the chip for the next gameweek, so sending the wrong one could waste a
chip, cancel one the user has activated, or cost a large points hit.
"""

import pytest

from airsenal.apply.chips import (
    LINEUP_CHIPS,
    TRANSFER_CHIPS,
    ChipUnavailableError,
    chip_to_send,
)
from airsenal.game.enums import Chip
from airsenal.game.mappings import api_names_by_chip


def entry_chips(**statuses):
    """The API's list of chips, which are available unless given another status."""
    return [
        {"name": name, "status_for_entry": statuses.get(chip.value, "available")}
        for chip, name in api_names_by_chip.items()
    ]


def sent_with(chip):
    return TRANSFER_CHIPS if chip in TRANSFER_CHIPS else LINEUP_CHIPS


def test_each_chip_is_sent_with_one_request():
    assert {Chip.WILDCARD, Chip.FREE_HIT} == TRANSFER_CHIPS
    assert {Chip.BENCH_BOOST, Chip.TRIPLE_CAPTAIN} == LINEUP_CHIPS


@pytest.mark.parametrize("chip", Chip)
def test_available_chip_is_played(chip):
    assert chip_to_send(chip, sent_with(chip), entry_chips()) == chip


@pytest.mark.parametrize("chip", Chip)
def test_chip_not_sent_with_other_request(chip):
    other = LINEUP_CHIPS if chip in TRANSFER_CHIPS else TRANSFER_CHIPS
    assert chip_to_send(chip, other, entry_chips()) is None


@pytest.mark.parametrize("chip", Chip)
def test_active_chip_is_kept(chip):
    """Sending no chip would cancel it."""
    chips = entry_chips(**{chip.value: "active"})
    assert chip_to_send(None, sent_with(chip), chips) == chip
    assert chip_to_send(chip, sent_with(chip), chips) == chip


@pytest.mark.parametrize("chip", Chip)
@pytest.mark.parametrize("status", ["played", "unavailable"])
def test_unavailable_chip_raises(chip, status):
    with pytest.raises(ChipUnavailableError, match="not available"):
        chip_to_send(chip, sent_with(chip), entry_chips(**{chip.value: status}))


def test_only_one_chip_per_gameweek():
    with pytest.raises(ChipUnavailableError, match="bench boost is already active"):
        chip_to_send(Chip.WILDCARD, TRANSFER_CHIPS, entry_chips(bench_boost="active"))


def test_unknown_chip_is_ignored():
    chips = [{"name": "manager", "status_for_entry": "active"}, *entry_chips()]
    assert chip_to_send(None, LINEUP_CHIPS, chips) is None
