"""
Bringing the database up to date with the FPL API.

Adds fixtures, results and players that have appeared since the last update,
refreshes player attributes, and records transactions for players the entry has
bought or sold.
"""

from typing import Any

from sqlalchemy.orm.session import Session

from airsenal.core.caching import clear_query_caches
from airsenal.core.console import console
from airsenal.core.logging import get_logger
from airsenal.db.models import Player
from airsenal.db.queries.gameweeks import (
    get_last_complete_gameweek_in_db,
    next_gameweek,
)
from airsenal.db.queries.players import list_players
from airsenal.db.queries.scores import (
    get_last_complete_gameweek_of_player_scores_in_db,
)
from airsenal.db.queries.teams import database_is_empty
from airsenal.db.queries.transactions import count_transactions
from airsenal.db.session import session_scope
from airsenal.entry.history import update_squad
from airsenal.game.enums import Position
from airsenal.game.mappings import positions
from airsenal.game.season import CURRENT_SEASON
from airsenal.ingest.fixtures import fill_fixtures_from_api
from airsenal.ingest.player_attributes import (
    fill_attributes_table_from_api,
    fill_availability_for_season,
)
from airsenal.ingest.player_mappings import add_mappings
from airsenal.ingest.player_risks import fill_player_risks_from_api
from airsenal.ingest.player_scores import fill_playerscores_from_api
from airsenal.ingest.players import add_alternative_name, find_player_in_table
from airsenal.ingest.results import fill_results_from_api
from airsenal.remote.fpl_api import get_fetcher

logger = get_logger(__name__)


def update_transactions(season: str, fpl_team_id: int, dbsession: Session) -> None:
    """Bring the transactions table up to date with the FPL API."""
    if next_gameweek(fetcher=get_fetcher()) != 1:
        logger.info("Checking team")
        n_transfers_api = len(get_fetcher().get_fpl_transfer_data(fpl_team_id))
        n_transactions_db = count_transactions(season, fpl_team_id, dbsession)
        # DB has 2 rows per transfer, and rows for the 15 players selected in the
        # initial squad which are not returned by the transfers API
        n_transfers_db = (n_transactions_db - 15) / 2
        if n_transfers_db != n_transfers_api:
            update_squad(
                season=season,
                fpl_team_id=fpl_team_id,
                dbsession=dbsession,
            )
        else:
            logger.info("Team is up-to-date")
    else:
        logger.info("No transactions as season hasn't started")


def update_results(season: str, dbsession: Session) -> None:
    """
    Add results and player scores for gameweeks finished since the last update.

    Does nothing if both tables are already up to date.
    """
    fetcher = get_fetcher()
    gameweek = next_gameweek(fetcher=fetcher)
    if gameweek == 1:
        logger.info("Season hasn't started - skipping result updates")
        return

    last_finished = fetcher.get_last_finished_gameweek()
    if last_finished == 0:
        logger.info("No complete gameweeks - skipping result updates")
        return

    # The two tables are filled separately, so may be up to different gameweeks.
    last_results = get_last_complete_gameweek_in_db(season, dbsession=dbsession) or 0
    last_scores = (
        get_last_complete_gameweek_of_player_scores_in_db(season, dbsession=dbsession)
        or 0
    )
    if last_results == last_finished and last_scores == last_finished:
        logger.info("Match results up-to-date, skipping result updates")
        return
    if last_results > last_finished:
        msg = "Something strange has happened - DB has more recent results than API"
        raise RuntimeError(msg)

    if last_results < last_finished:
        logger.info("Updating results table ...")
        fill_results_from_api(
            gameweek_start=last_results + 1,
            gameweek_end=gameweek,
            season=season,
            dbsession=dbsession,
        )
    if last_scores < last_finished:
        logger.info("Updating playerscores table ...")
        fill_playerscores_from_api(
            season=season,
            gameweek_start=last_scores + 1,
            gameweek_end=gameweek,
            dbsession=dbsession,
        )


def update_players(season: str, dbsession: Session) -> int:
    """Add any players in the FPL API who are not in the player table."""
    players_from_db = list_players(
        position="all", team="all", season=season, dbsession=dbsession
    )
    player_data_from_api = {
        api_id: data
        for api_id, data in get_fetcher().get_player_summary_data().items()
        if positions.get(data["element_type"]) in Position  # i.e. not a manager
    }
    if len(players_from_db) > len(player_data_from_api):
        msg = "Something strange has happened - more players in DB than API"
        raise RuntimeError(msg)

    known_api_ids = {p.fpl_api_id for p in players_from_db}
    new_api_ids = [i for i in player_data_from_api if i not in known_api_ids]
    if not new_api_ids:
        logger.info("Player table already up-to-date.")
        return 0
    return add_players_to_db(new_api_ids, player_data_from_api, dbsession)


def add_players_to_db(
    new_api_ids: list[int],
    player_data_from_api: dict[int, dict[str, Any]],
    dbsession: Session,
) -> int:
    """
    Add players to the table, or update them if they are in it from a past season.

    Returns the number of players added or updated.
    """
    logger.info("Updating player table...")
    for api_id in new_api_ids:
        data = player_data_from_api[api_id]
        name = f"{data['first_name']} {data['second_name']}"
        opta_code = data["opta_code"]
        player = find_player_in_table(name, dbsession, opta_code=opta_code)
        if (
            player is not None
            and player.opta_code != opta_code
            and player.fpl_api_id in player_data_from_api
        ):
            # The names match, but this is someone else who is also in the API.
            player = None

        if player is None:
            logger.info("Adding player %s", name)
            player = Player(name=name)
            dbsession.add(player)
            dbsession.flush()  # add_mappings needs their player_id
            add_mappings(player, dbsession=dbsession)
        else:
            logger.info("Updating player %s", name)
            old_name = player.name
            player.name = name
            add_alternative_name(player, old_name, dbsession)
        player.fpl_api_id = api_id
        player.display_name = data.get("web_name")
        player.opta_code = opta_code

    dbsession.commit()
    return len(new_api_ids)


def update_attributes(season: str, dbsession: Session) -> None:
    """
    Update player attributes from the last complete gameweek onwards, and risks.

    The last complete gameweek is included as prices and availability can change between
    its matches finishing and the next deadline.
    """
    # 0 when there are no results in the database for this season yet
    last_in_db = get_last_complete_gameweek_in_db(season, dbsession=dbsession) or 0

    logger.info("Updating attributes table ...")
    fill_attributes_table_from_api(
        season=season,
        gameweek_start=last_in_db,
        dbsession=dbsession,
    )
    # The API only has availability for the next gameweek, so fill it for previous
    # gameweeks in the same way as for past seasons.
    fill_availability_for_season(season, dbsession)
    fill_player_risks_from_api(season, dbsession=dbsession)


def update_tables(
    season: str, do_attributes: bool, fpl_team_id: int, session: Session
) -> None:
    """
    Update every table from the FPL API.

    Raises:
        ValueError: `season` is not the current season, which is the only one available
            from the live API.
    """
    if season != CURRENT_SEASON:
        msg = (
            f"Can only update from the FPL API for the current season "
            f"({CURRENT_SEASON}), not {season}. Rebuild a past season with "
            "`airsenal db create` instead."
        )
        raise ValueError(msg)
    with console.status("Updating the database..."):
        num_new_players = update_players(season, session)

        # update player attributes (if requested)
        if not do_attributes and num_new_players > 0:
            logger.info("New players added - enforcing update of attributes table")
            do_attributes = True
        if do_attributes:
            update_attributes(season, session)

        # update fixtures (which may have been rescheduled)
        logger.info("Updating fixture table...")
        fill_fixtures_from_api(season, session)
        # fixtures may have moved to a different gameweek, so clear any cached
        # gameweek queries
        clear_query_caches()
        update_results(season, session)
        update_transactions(season, fpl_team_id, session)


def update_database(season: str, attributes: bool, fpl_team_id: int | None) -> None:
    """Update database tables from current FPL data."""
    fpl_team_id = fpl_team_id or get_fetcher().FPL_TEAM_ID
    if not fpl_team_id:
        msg = "FPL team ID must be specified in args, config, or env"
        raise ValueError(msg)

    with session_scope() as session:
        if database_is_empty(session):
            logger.warning("Database is empty, run 'airsenal db create' first")
            return

        update_tables(season, attributes, fpl_team_id, session)
