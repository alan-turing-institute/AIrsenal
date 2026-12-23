"""How much a player in the squad can be sold for."""

from sqlalchemy.orm import Session

from airsenal.core.logging import get_logger
from airsenal.db.queries.gameweeks import next_gameweek
from airsenal.db.queries.players import get_player
from airsenal.db.session import get_session
from airsenal.squad.player import SquadPlayer

logger = get_logger(__name__)


def sell_price(
    player: SquadPlayer,
    *,
    price_now: int | None = None,
    gameweek: int | None = None,
    season: str,
    dbsession: Session | None = None,
) -> int:
    """
    The selling price of a player in the squad in a gameweek.

    If a player's price has risen since you bought them you get half of the increase,
    rounded down.

    Args:
        price_now: The player's current price. Defaults to their price in the database.
    """
    price_bought = player.purchase_price

    if not price_now:
        dbsession = get_session(dbsession)
        gameweek = next_gameweek() if gameweek is None else gameweek
        player_db = get_player(player.player_id, dbsession=dbsession)
        if player_db:
            price_now = player_db.price(gameweek, season)

    # if all else fails just use the purchase price as the sale price for the player
    if not price_now:
        logger.warning(
            "Using purchase price as sale price for %s, %s",
            player.player_id,
            player,
        )
        price_now = price_bought

    if price_now > price_bought:
        return (price_now + price_bought) // 2
    return price_now
