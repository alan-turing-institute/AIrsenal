"""Reading and recording the transaction history."""

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from airsenal.core.logging import get_logger
from airsenal.db.models import Transaction
from airsenal.db.session import get_session

logger = get_logger(__name__)


def count_transactions(
    season: str, fpl_team_id: int, dbsession: Session | None = None
) -> int:
    """How many transactions the database holds for a team in a season."""
    dbsession = get_session(dbsession)
    return (
        dbsession.scalar(
            select(func.count(Transaction.id)).where(
                Transaction.fpl_team_id == fpl_team_id,
                Transaction.season == season,
            )
        )
        or 0
    )


def transaction_exists(
    player_id: int,
    gameweek: int,
    in_or_out: int,
    price: int,
    season: str,
    fpl_team_id: int,
    time: str,
    dbsession: Session | None = None,
) -> bool:
    """
    Whether this buy (in_or_out=1) or sell (in_or_out=-1) is already recorded.

    Raises:
        ValueError: It is recorded more than once.
    """
    dbsession = get_session(dbsession)
    n_transactions = (
        dbsession.scalar(
            select(func.count(Transaction.id)).where(
                Transaction.player_id == player_id,
                Transaction.gameweek == gameweek,
                Transaction.bought_or_sold == in_or_out,
                Transaction.price == price,
                Transaction.season == season,
                Transaction.fpl_team_id == fpl_team_id,
                Transaction.time == time,
            )
        )
        or 0
    )
    if n_transactions > 1:
        msg = (
            f"Database error: {n_transactions} transactions in the database with "
            f"parameters: player_id={player_id}, gameweek={gameweek}, "
            f"in_or_out={in_or_out}, fpl_team_id={fpl_team_id}, time={time}. "
            "Should be at most 1."
        )
        raise ValueError(msg)
    return n_transactions == 1


def add_transaction(
    player_id: int,
    tag: str,
    gameweek: int,
    in_or_out: int,
    price: int,
    season: str,
    free_hit: int,
    counts_as_transfer: int,
    fpl_team_id: int,
    time: str,
    dbsession: Session | None = None,
) -> None:
    """
    Record a buy (in_or_out=1) or a sell (in_or_out=-1), without committing it.

    The caller must commit, after adding every transaction that belongs together. If
    only some of them were saved then the squad would be wrong.

    Args:
        counts_as_transfer: 0 if this did not use a free transfer, i.e. for a wildcard,
            a free hit or the initial squad.
    """
    dbsession = get_session(dbsession)
    t = Transaction(
        player_id=player_id,
        gameweek=gameweek,
        bought_or_sold=in_or_out,
        price=price,
        season=season,
        tag=tag,
        free_hit=free_hit,
        counts_as_transfer=counts_as_transfer,
        fpl_team_id=fpl_team_id,
        time=time,
    )
    dbsession.add(t)
