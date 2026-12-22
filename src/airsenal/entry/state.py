"""The state of the user's own entry, combining the database and the FPL API."""

from collections import Counter
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from airsenal.core.logging import get_logger
from airsenal.db.models import Player, Transaction
from airsenal.db.queries.gameweeks import next_gameweek
from airsenal.db.queries.players import get_player_from_api_id
from airsenal.db.session import get_session
from airsenal.game.enums import Chip
from airsenal.game.mappings import chips_by_api_name
from airsenal.game.scoring import free_transfers_after
from airsenal.game.season import CURRENT_SEASON
from airsenal.remote.errors import (
    RemoteConnectionError,
    RemoteError,
    RemoteHTTPError,
)
from airsenal.remote.fpl_api import FPLDataFetcher, get_fetcher
from airsenal.squad.squad import Squad

logger = get_logger(__name__)


def get_bank(
    gameweek: int | None = None,
    season: str = CURRENT_SEASON,
    fpl_team_id: int | None = None,
    fetcher: FPLDataFetcher | None = None,
) -> int:
    """
    How much money this entry had in the bank before a gameweek.

    `gameweek` defaults to the most recent, and `fpl_team_id` to `$FPL_TEAM_ID`.
    """
    fetcher = fetcher if fetcher is not None else get_fetcher()
    if season != CURRENT_SEASON:
        msg = "Calculating the bank for past seasons not yet implemented"
        raise RuntimeError(msg)

    if not fpl_team_id:
        fpl_team_id = fetcher.FPL_TEAM_ID
    # check if we're logged in, which will let us get the most up-to-date info
    try:
        return fetcher.get_current_bank(fpl_team_id)
    except RemoteError:
        logger.warning(
            "Failed to get actual bank from a logged in API. "
            "Will try to estimate it from the API without logging in, which will "
            "not include any transfers made in the current gameweek.",
            exc_info=True,
        )
        data = fetcher.get_fpl_team_history_data(fpl_team_id)
        if "current" not in data or len(data["current"]) <= 0:
            return 0

        if gameweek and isinstance(gameweek, int):
            for entry in data["current"]:
                if entry["event"] == gameweek - 1:  # value after previous gameweek
                    return int(entry["bank"])
        # otherwise, return the most recent value
        return int(data["current"][-1]["bank"])


def get_entry_start_gameweek(
    fpl_team_id: int, fetcher: FPLDataFetcher | None = None
) -> int:
    """
    The gameweek an entry started, i.e. the first one with picks in the API.

    Raises:
        RemoteHTTPError: The API gave an error other than a 404, so we can't tell
            whether the entry has started.
    """
    fetcher = fetcher if fetcher is not None else get_fetcher()
    starting_gameweek = 1
    while starting_gameweek < next_gameweek():
        try:
            if get_players_for_gameweek(
                starting_gameweek, fpl_team_id, fetcher=fetcher
            ):
                return starting_gameweek
            starting_gameweek += 1
        except RemoteHTTPError as e:
            # Only a 404 means the entry had no picks. Any other error, e.g. while the
            # API is being updated, would make an existing entry look like a new one.
            if e.status_code != 404:
                raise
            starting_gameweek += 1
        except RemoteConnectionError:
            logger.warning(
                "Failed to connect to the API. Assuming team %s"
                " was entered in GW1 which may be incorrect.",
                fpl_team_id,
                exc_info=True,
            )
            return 1

    # No picks in any gameweek, or the season has not started, so assume the entry
    # starts in the next gameweek.
    return next_gameweek()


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


def get_free_transfers(
    gameweek: int | None = None,
    season: str = CURRENT_SEASON,
    fpl_team_id: int | None = None,
    fetcher: FPLDataFetcher | None = None,
    dbsession: Session | None = None,
    is_replay: bool = False,
) -> int:
    """
    How many free transfers this entry had before a gameweek.

    `gameweek` defaults to the most recent, and `fpl_team_id` to `$FPL_TEAM_ID`.
    """
    fetcher = fetcher if fetcher is not None else get_fetcher()
    dbsession = get_session(dbsession)
    fpl_team_id = fpl_team_id if fpl_team_id is not None else fetcher.FPL_TEAM_ID
    if season == CURRENT_SEASON and not is_replay:
        # we will use the API to estimate num transfers
        if fpl_team_id is None:
            msg = "FPL team ID is required to estimate free transfers from the API"
            raise RuntimeError(msg)

        # If logged in we can get the actual number of free transfers, but only for the
        # next gameweek.
        if gameweek is None or gameweek == next_gameweek():
            try:
                return fetcher.get_num_free_transfers(fpl_team_id)
            except RemoteError:
                logger.warning(
                    "Failed to get actual free transfers from a logged in API. "
                    "Will try to estimate it from the API without logging in, which "
                    "will not include any transfers used in the current gameweek.",
                    exc_info=True,
                )
        # try to calculate free transfers based on previous transfer history in API
        try:
            data = fetcher.get_fpl_team_history_data(fpl_team_id)
            num_free_transfers = 1
            if "current" in data and len(data["current"]) > 0:
                starting_gameweek = get_entry_start_gameweek(
                    fpl_team_id, fetcher=fetcher
                )
                rebuilt_in_history = rebuilt_gameweeks_from_history(data)
                # Update the number of free transfers for each gameweek in order, from
                # the one after the entry started to the one before `gameweek`.
                for entry in sorted(data["current"], key=lambda e: e["event"]):
                    if entry["event"] <= starting_gameweek:
                        continue
                    if gameweek is not None and entry["event"] >= gameweek:
                        break
                    num_free_transfers = free_transfers_after(
                        entry["event_transfers"],
                        num_free_transfers,
                        rebuilds_squad=entry["event"] in rebuilt_in_history,
                    )
            return num_free_transfers
        except RemoteError:
            logger.warning(
                "Failed to estimate free transfers from the API. "
                "Will estimate from the DB instead, which may be out of date.",
                exc_info=True,
            )

    # historical/simulated data or API failed - fetch from database
    transactions = dbsession.scalars(
        select(Transaction)
        .where(
            Transaction.fpl_team_id == fpl_team_id,
            Transaction.season == season,
            Transaction.bought_or_sold == 1,
        )
        .order_by(Transaction.gameweek, Transaction.id)
    ).all()
    if len(transactions) == 0:
        return 1
    starting_gameweek = transactions[0].gameweek
    gameweek_transactions: Counter[int] = Counter()
    rebuilt_gameweeks: set[int] = set()
    for t in transactions:
        # Players added by a wildcard, a free hit or in the initial squad don't use any
        # free transfers. You start gaining free transfers the gameweek after the
        # initial squad, but the number doesn't change in a gameweek with one of these
        # chips.
        if not t.counts_as_transfer:
            if t.gameweek != starting_gameweek:
                rebuilt_gameweeks.add(t.gameweek)
            continue
        gameweek_transactions[t.gameweek] += 1
    num_free_transfers = 1
    if gameweek is None and (season != CURRENT_SEASON or is_replay):
        msg = "Gameweek must be specified for historical data"
        raise ValueError(msg)
    gameweek = gameweek or next_gameweek()
    for previous_gameweek in range(starting_gameweek + 1, gameweek):
        num_free_transfers = free_transfers_after(
            gameweek_transactions[previous_gameweek],
            num_free_transfers,
            rebuilds_squad=previous_gameweek in rebuilt_gameweeks,
        )

    return num_free_transfers


def get_players_for_gameweek(
    gameweek: int,
    fpl_team_id: int | None = None,
    fetcher: FPLDataFetcher | None = None,
) -> list[Player]:
    """The players an entry had in a gameweek, from the FPL API."""
    fetcher = fetcher if fetcher is not None else get_fetcher()
    if not fpl_team_id:
        fpl_team_id = fetcher.FPL_TEAM_ID

    player_data = fetcher.get_fpl_team_data(gameweek, fpl_team_id)["picks"]
    player_api_id_list = [p["element"] for p in player_data]
    players: list[Player] = []
    for api_id in player_api_id_list:
        player = get_player_from_api_id(api_id)
        if player is None:
            logger.warning("Unable to find player with fpl_api_id %s", api_id)
            continue
        players.append(player)
    return players


def get_current_squad_from_api(
    *,
    gameweek: int | None = None,
    fpl_team_id: int,
    fetcher: FPLDataFetcher | None = None,
) -> Squad:
    """
    The entry's current squad and bank, from the FPL API.

    Requires the data fetcher to be logged in.
    """
    fetcher = fetcher if fetcher is not None else get_fetcher()
    gameweek = next_gameweek() if gameweek is None else gameweek
    picks = fetcher.get_current_picks(fpl_team_id)

    squad = Squad(season=CURRENT_SEASON)
    for p in picks.values():
        player = get_player_from_api_id(p["element"])
        if not player:
            continue
        squad.add_player(
            player,
            price=p["purchase_price"],
            gameweek=gameweek,
            check_budget=False,
            check_team=False,
        )
    squad.budget = get_bank(
        fpl_team_id=fpl_team_id, season=CURRENT_SEASON, fetcher=fetcher
    )

    return squad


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
