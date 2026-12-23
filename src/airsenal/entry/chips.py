"""The chips the user's own entry has played, has left, or has already activated."""

from collections.abc import Iterable
from typing import Any

from airsenal.core.logging import get_logger
from airsenal.db.queries.gameweeks import next_gameweek
from airsenal.game.chips import chips_used_up
from airsenal.game.enums import Chip
from airsenal.game.mappings import chips_by_api_name
from airsenal.game.season import CURRENT_SEASON
from airsenal.remote.errors import RemoteError
from airsenal.remote.fpl_api import FPLDataFetcher, get_fetcher

logger = get_logger(__name__)


def available_chips(
    gameweek: int,
    season: str = CURRENT_SEASON,
    fpl_team_id: int | None = None,
    fetcher: FPLDataFetcher | None = None,
    *,
    chips_played: Iterable[tuple[int, Chip]] = (),
) -> frozenset[Chip]:
    """
    The chips the entry has left to play in `gameweek`.

    If given a fetcher this comes from the API. Without a login it is worked out from
    the chips in the entry's public history, or if that fails too then no chips are
    available. Without a fetcher (e.g. in a replay) `chips_played` is used
    instead.
    """
    if fetcher is None:
        return frozenset(Chip) - set(chips_used_up(chips_played, gameweek, season))
    try:
        names = fetcher.get_available_chips(fpl_team_id)
    except RemoteError:
        logger.warning(
            "Failed to get available chips from a logged in API. Will work them out "
            "from the chips played in past gameweeks."
        )
        return _chips_left_from_history(gameweek, season, fpl_team_id, fetcher)
    unknown = sorted(set(names) - set(chips_by_api_name))
    if unknown:
        logger.warning("Ignoring chips AIrsenal does not know: %s", unknown)
    return frozenset(
        chips_by_api_name[name] for name in names if name in chips_by_api_name
    )


def _chips_left_from_history(
    gameweek: int, season: str, fpl_team_id: int | None, fetcher: FPLDataFetcher
) -> frozenset[Chip]:
    """The chips not yet played in the entry's history, which doesn't need a login."""
    try:
        history = fetcher.get_fpl_team_history_data(fpl_team_id)
    except RemoteError:
        logger.warning("Failed to get the chips already played, so won't play any.")
        return frozenset()
    played = [
        (chip["event"], chips_by_api_name.get(chip["name"]))
        for chip in history.get("chips", [])
    ]
    return frozenset(Chip) - set(chips_used_up(played, gameweek, season))


def active_chip(entry_chips: list[dict[str, Any]]) -> Chip | None:
    """
    The chip already activated for the next gameweek, if any.

    Args:
        entry_chips: From `FPLDataFetcher.get_chips`.
    """
    return next(
        (
            chips_by_api_name[chip["name"]]
            for chip in entry_chips
            if chip["status_for_entry"] == "active"
            and chip["name"] in chips_by_api_name
        ),
        None,
    )


def chip_used_in_gameweek(
    gameweek: int, fpl_team_id: int | None = None, fetcher: FPLDataFetcher | None = None
) -> Chip | None:
    """The chip the entry played in a gameweek, or None if it played none."""
    fetcher = fetcher if fetcher is not None else get_fetcher(fpl_team_id)
    if fpl_team_id is None:
        fpl_team_id = fetcher.FPL_TEAM_ID
    fpl_team_data = fetcher.get_fpl_team_data(gameweek, fpl_team_id)
    if not fpl_team_data:
        return None
    # This may be missing or null if no chip was played.
    active_chip = fpl_team_data.get("active_chip")
    return chips_by_api_name.get(active_chip) if active_chip else None


def active_chip_in_gameweek(
    gameweek: int, fpl_team_id: int | None, fetcher: FPLDataFetcher | None
) -> Chip | None:
    """The chip the entry has activated for `gameweek`, if that is the next one."""
    if fetcher is None or gameweek != next_gameweek():
        return None
    try:
        return active_chip(fetcher.get_chips(fpl_team_id))
    except RemoteError:
        return None


def rebuilt_gameweeks_from_history(data: dict[str, Any]) -> set[int]:
    """
    The gameweeks an entry played a wildcard or free hit in, from its history.

    Args:
        data: From `get_fpl_team_history_data`. Its "chips" list has the API's name for
            each chip and the gameweek it was played in.
    """
    return {
        chip["event"]
        for chip in data.get("chips", [])
        if (played := chips_by_api_name.get(chip["name"])) is not None
        and played.rebuilds_squad
    }
