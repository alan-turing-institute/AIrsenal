"""
Choosing which chip to send to the FPL API.

Wildcards and free hits are played with transfers, and bench boosts and triple captains
with the lineup. Both requests have a "chip" field, which sets the chip for the next
gameweek, so leaving it empty cancels a chip that was already activated.
"""

from collections.abc import Collection
from typing import Any

from airsenal.core.lookup import ConfigError
from airsenal.db.queries.predictions import get_latest_optimization_run
from airsenal.db.session import get_session
from airsenal.game.enums import Chip
from airsenal.game.mappings import chips_by_api_name
from airsenal.game.season import CURRENT_SEASON

TRANSFER_CHIPS = frozenset(chip for chip in Chip if chip.rebuilds_squad)
LINEUP_CHIPS = frozenset(Chip) - TRANSFER_CHIPS


class ChipUnavailableError(ConfigError):
    """The suggested chip can't be played in the next gameweek."""


def chip_label(chip: Chip) -> str:
    """How to write a chip's name in a message, e.g. "free hit"."""
    return chip.replace("_", " ")


def suggested_chip(gameweek: int, fpl_team_id: int | None = None) -> Chip | None:
    """The chip the latest optimization run suggests playing in `gameweek`, if any."""
    run = get_latest_optimization_run(
        CURRENT_SEASON, fpl_team_id, dbsession=get_session()
    )
    if run is None or run.gameweek != gameweek or not run.chip_played:
        return None
    return Chip(run.chip_played)


def active_chip(entry_chips: list[dict[str, Any]]) -> Chip | None:
    """The chip already activated for the next gameweek, if any."""
    return next(
        (
            chips_by_api_name[chip["name"]]
            for chip in entry_chips
            if chip["status_for_entry"] == "active"
            and chip["name"] in chips_by_api_name
        ),
        None,
    )


def chip_to_send(
    suggested: Chip | None,
    sent_with: Collection[Chip],
    entry_chips: list[dict[str, Any]],
) -> Chip | None:
    """
    The chip to include in a request, keeping one that is already active.

    Args:
        suggested: The chip AIrsenal wants to play in the next gameweek.
        sent_with: The chips this type of request can play, `TRANSFER_CHIPS` or
            `LINEUP_CHIPS`. Any other chip is ignored.
        entry_chips: From `FPLDataFetcher.get_chips`.

    Raises:
        ChipUnavailableError: The suggested chip has been used, or a different one is
            active.
    """
    active = active_chip(entry_chips)
    if suggested is None or suggested not in sent_with:
        return active if active in sent_with else None
    if suggested == active:
        return active
    if active is not None:
        msg = (
            f"Can't play your {chip_label(suggested)}, as your {chip_label(active)} is "
            "already active in the next gameweek."
        )
        raise ChipUnavailableError(msg)
    if not any(
        chips_by_api_name.get(chip["name"]) == suggested
        and chip["status_for_entry"] == "available"
        for chip in entry_chips
    ):
        msg = f"Your {chip_label(suggested)} is not available in the next gameweek."
        raise ChipUnavailableError(msg)
    return suggested
