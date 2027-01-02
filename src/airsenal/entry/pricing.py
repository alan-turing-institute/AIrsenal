"""The selling prices of the players in the user's own entry, from the FPL API."""

from sqlalchemy.orm import Session

from airsenal.core.logging import get_logger
from airsenal.db.queries.gameweeks import next_gameweek
from airsenal.db.queries.players import get_player
from airsenal.db.session import get_session
from airsenal.game.season import CURRENT_SEASON
from airsenal.remote.errors import RemoteError
from airsenal.remote.fpl_api import FPLDataFetcher, get_fetcher
from airsenal.squad.player import SquadPlayer
from airsenal.squad.pricing import sell_price
from airsenal.squad.squad import Squad

logger = get_logger(__name__)


def set_selling_prices(
    squad: Squad,
    *,
    fpl_team_id: int,
    fetcher: FPLDataFetcher,
    dbsession: Session | None = None,
) -> None:
    """
    Set the `selling_price` of each player in the entry's squad from the FPL API.

    Players without a selling price in the API, e.g. if not logged in, have it
    calculated from their current price in the API. If that is not available either
    their `selling_price` is None, so the squad uses their price in the database.
    """
    api_ids = {}
    for player in squad.players:
        player_db = get_player(player.player_id, dbsession=dbsession)
        api_ids[player.player_id] = player_db.fpl_api_id if player_db else None

    # Each request is only made once, not for every player, as failed requests are slow.
    try:
        picks = fetcher.get_current_picks(fpl_team_id)
    except RemoteError:
        logger.warning(
            "Failed to get selling prices from a logged in API. Will calculate them "
            "from the players' current prices instead."
        )
        picks = {}
    for player in squad.players:
        pick = picks.get(api_ids[player.player_id], {})
        player.selling_price = pick.get("selling_price")

    unpriced = [p for p in squad.players if p.selling_price is None]
    if not unpriced:
        return
    try:
        summary = fetcher.get_player_summary_data()
    except RemoteError:
        logger.warning(
            "Failed to get current prices from the API. Will use the latest prices in "
            "the database instead, which may be out of date."
        )
        return
    for player in unpriced:
        api_id = api_ids[player.player_id]
        if api_id in summary:
            player.selling_price = sell_price(
                player,
                price_now=summary[api_id]["now_cost"],
                season=squad.season,
                dbsession=dbsession,
            )


def entry_sell_price(
    player: SquadPlayer,
    *,
    gameweek: int | None = None,
    season: str,
    fetcher: FPLDataFetcher | None = None,
    dbsession: Session | None = None,
) -> int:
    """
    The price the entry can sell a player for, from the FPL API if possible.

    If the API doesn't have a selling price it is calculated by
    `airsenal.squad.pricing.sell_price`, from the player's current price in the API, or
    in the database if that is not available either.
    """
    fetcher = fetcher if fetcher is not None else get_fetcher()
    gameweek = next_gameweek() if gameweek is None else gameweek
    dbsession = get_session(dbsession)

    price_now = None
    player_db = get_player(player.player_id, dbsession=dbsession)
    if (
        season == CURRENT_SEASON
        and gameweek >= next_gameweek()
        and player_db is not None
        and player_db.fpl_api_id is not None
    ):
        api_id = player_db.fpl_api_id
        # first try getting the actual sale price from a logged in API
        selling_price = selling_price_from_api(api_id, player, fetcher=fetcher)
        if selling_price is not None:
            return selling_price
        # no selling price available, so use the player's current price
        try:
            price_now = fetcher.get_player_summary_data()[api_id]["now_cost"]
        except Exception:
            logger.warning(
                "Failed to get current price of %s from API. "
                "Will attempt to use latest price in DB instead.",
                player,
                exc_info=True,
            )

    return sell_price(
        player,
        price_now=price_now,
        gameweek=gameweek,
        season=season,
        dbsession=dbsession,
    )


def selling_price_from_api(
    api_id: int,
    player: SquadPlayer,
    fetcher: FPLDataFetcher | None = None,
) -> int | None:
    """
    This player's selling price from the FPL API, or None if it is not available.

    The API only has selling prices for players in the entry's squad.
    """
    fetcher = fetcher if fetcher is not None else get_fetcher()
    try:
        picks = fetcher.get_current_picks()
    except Exception:
        logger.warning(
            "Failed to get the current picks from the FPL API to price %s. "
            "Will estimate based on the player's current price instead",
            player,
            exc_info=True,
        )
        return None

    if api_id not in picks:
        logger.debug(
            "%s is not in the FPL team's current picks, so the API has no sale "
            "price for them; using their current price instead",
            player,
        )
        return None

    try:
        return int(picks[api_id]["selling_price"])
    except (KeyError, TypeError, ValueError):
        logger.warning(
            "The FPL API returned no usable selling price for %s. "
            "Will estimate based on the player's current price instead",
            player,
            exc_info=True,
        )
        return None
