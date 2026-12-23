"""Writing an optimised plan into the database."""

from collections.abc import Iterable
from datetime import datetime

from sqlalchemy.orm import Session

from airsenal.core.logging import get_logger
from airsenal.db.models import OptimizationRun, TransferSuggestion
from airsenal.db.queries.players import get_player
from airsenal.db.queries.transactions import add_transaction
from airsenal.db.session import get_session
from airsenal.game.enums import Chip
from airsenal.game.season import CURRENT_SEASON
from airsenal.optimization.plan import Plan
from airsenal.squad.squad import Squad

logger = get_logger(__name__)

# (player id, price): the fields that differ between the Transaction rows written
# together.
type PricedPlayer = tuple[int, int]


def _add_suggestions(
    player_ids: Iterable[int],
    in_or_out: int,
    gameweek: int,
    points_gain: float,
    chip: Chip | None,
    season: str,
    fpl_team_id: int,
    timestamp: str,
    dbsession: Session,
) -> None:
    """Add one suggestion row per player. Does not commit."""
    for player_id in player_ids:
        suggestion = TransferSuggestion()
        suggestion.player_id = player_id
        suggestion.in_or_out = in_or_out
        suggestion.gameweek = gameweek
        suggestion.points_gain = points_gain
        suggestion.timestamp = timestamp
        suggestion.season = season
        suggestion.fpl_team_id = fpl_team_id
        suggestion.chip_played = str(chip) if chip else None
        dbsession.add(suggestion)


def _add_transactions(
    priced_players: Iterable[PricedPlayer],
    in_or_out: int,
    tag: str,
    gameweek: int,
    season: str,
    free_hit: int,
    counts_as_transfer: int,
    fpl_team_id: int,
    time: str,
    dbsession: Session | None,
) -> None:
    """Add one transaction row per priced player."""
    for player_id, price in priced_players:
        add_transaction(
            player_id=player_id,
            gameweek=gameweek,
            in_or_out=in_or_out,
            price=price,
            season=season,
            tag=tag,
            free_hit=free_hit,
            counts_as_transfer=counts_as_transfer,
            fpl_team_id=fpl_team_id,
            time=time,
            dbsession=dbsession,
        )


def _buy_prices(
    player_ids: Iterable[int],
    gameweek: int,
    season: str,
    dbsession: Session,
) -> Iterable[PricedPlayer]:
    """What each player cost, skipping any with no price in the database."""
    for player_id in player_ids:
        player = get_player(player_id, dbsession=dbsession)
        if player is None:
            logger.warning("Failed to find player %s in db for transaction", player_id)
            continue
        price = player.price(gameweek, season)
        if price is None:
            logger.warning(
                "No %s price for player %s, skipping transaction", season, player_id
            )
            continue
        yield player_id, price


def fill_suggestion_table(
    baseline_score: float,
    best_plan: Plan,
    season: str,
    fpl_team_id: int,
    dbsession: Session | None = None,
) -> None:
    """
    Write an optimised plan's suggested transfers into the database.

    The run is recorded even if there are no transfers, so that `airsenal apply` doesn't
    use the suggestions from an earlier one.
    """
    dbsession = get_session(dbsession)
    timestamp = str(datetime.now())
    points_gain = best_plan.total_score - baseline_score
    chip = best_plan.outcomes[0].chip if best_plan.outcomes else None
    dbsession.add(
        OptimizationRun(
            timestamp=timestamp,
            season=season,
            fpl_team_id=fpl_team_id,
            gameweek=best_plan.root_gameweek,
            chip_played=str(chip) if chip else None,
            is_new_squad=False,
        )
    )

    for outcome in best_plan.outcomes:
        for players, in_or_out in (
            (outcome.players_out, -1),
            (outcome.players_in, 1),
        ):
            _add_suggestions(
                players,
                in_or_out,
                gameweek=outcome.gameweek,
                points_gain=points_gain,
                chip=outcome.chip,
                season=season,
                fpl_team_id=fpl_team_id,
                timestamp=timestamp,
                dbsession=dbsession,
            )
    dbsession.commit()


def fill_transaction_table(
    starting_squad: Squad,
    best_plan: Plan,
    *,
    tag: str,
    season: str,
    fpl_team_id: int,
    dbsession: Session | None = None,
) -> None:
    """
    Record an optimised plan's transfers in the transactions table.

    For simulating a season only: when playing the real one, the transactions
    table is kept up to date from the FPL API instead.
    """
    dbsession = get_session(dbsession)
    if not best_plan.outcomes:
        msg = (
            "Cannot record transfers for an empty plan: a transfer optimizer must "
            "return one outcome per gameweek it was asked about."
        )
        raise ValueError(msg)
    outcome = best_plan.outcomes[0]
    fill_gameweek = outcome.gameweek
    free_hit = int(outcome.chip is Chip.FREE_HIT)
    # A wildcard or free hit does not use any free transfers, so its players are not
    # counted when calculating the free transfers for the next gameweek.
    counts_as_transfer = int(not outcome.move.rebuilds_squad)
    time = datetime.now().isoformat()

    sold = (
        (
            player_id,
            starting_squad.get_sell_price_for_player(
                player_id,
                gameweek=fill_gameweek,
                dbsession=dbsession,
            ),
        )
        for player_id in outcome.players_out
    )
    for priced_players, in_or_out in (
        (sold, -1),
        (_buy_prices(outcome.players_in, fill_gameweek, season, dbsession), 1),
    ):
        _add_transactions(
            priced_players,
            in_or_out,
            gameweek=fill_gameweek,
            season=season,
            tag=tag,
            free_hit=free_hit,
            counts_as_transfer=counts_as_transfer,
            fpl_team_id=fpl_team_id,
            time=time,
            dbsession=dbsession,
        )
    dbsession.commit()


def fill_initial_suggestion_table(
    squad: Squad,
    *,
    chip: Chip | None = None,
    tag: str,
    gameweek: int,
    season: str = CURRENT_SEASON,
    fpl_team_id: int,
    dbsession: Session | None = None,
) -> None:
    """
    Record a from-scratch squad as fifteen "in" suggestions for `gameweek`.

    Args:
        chip: The bench boost or triple captain to play in `gameweek`, if any.
    """
    dbsession = get_session(dbsession)
    timestamp = str(datetime.now())
    dbsession.add(
        OptimizationRun(
            timestamp=timestamp,
            season=season,
            fpl_team_id=fpl_team_id,
            gameweek=gameweek,
            chip_played=str(chip) if chip else None,
            is_new_squad=True,
        )
    )
    _add_suggestions(
        [player.player_id for player in squad.players],
        in_or_out=1,
        gameweek=gameweek,
        points_gain=squad.get_expected_points(tag, gameweek),
        chip=chip,
        season=season,
        fpl_team_id=fpl_team_id,
        timestamp=timestamp,
        dbsession=dbsession,
    )
    dbsession.commit()


def fill_initial_transaction_table(
    squad: Squad,
    *,
    tag: str,
    gameweek: int,
    season: str = CURRENT_SEASON,
    fpl_team_id: int,
    dbsession: Session | None = None,
) -> None:
    """
    Record a from-scratch squad build in the transactions table.

    For simulating a season only: when playing the real one, the transactions
    table is kept up to date from the FPL API instead.
    """
    dbsession = get_session(dbsession)
    _add_transactions(
        [(player.player_id, player.purchase_price) for player in squad.players],
        in_or_out=1,
        gameweek=gameweek,
        season=season,
        tag=tag,
        free_hit=0,
        # Picking an initial squad does not use any transfers.
        counts_as_transfer=0,
        fpl_team_id=fpl_team_id,
        time=datetime.now().isoformat(),
        dbsession=dbsession,
    )
    dbsession.commit()
