"""Creating the database from scratch, including historical and current-season data."""

from sqlalchemy.orm.session import Session

from airsenal.core.console import console
from airsenal.core.logging import get_logger
from airsenal.db.queries.teams import database_is_empty
from airsenal.db.session import clean_database, session_scope
from airsenal.entry.history import record_initial_squad_transactions
from airsenal.game.season import CURRENT_SEASON, get_past_seasons, sort_seasons
from airsenal.ingest.fifa_ratings import make_fifa_ratings_table
from airsenal.ingest.fixtures import make_fixture_table
from airsenal.ingest.player_attributes import make_attributes_table
from airsenal.ingest.player_risks import (
    fill_player_risks_for_past_season,
    fill_player_risks_from_api,
)
from airsenal.ingest.player_scores import make_playerscore_table
from airsenal.ingest.players import make_player_table
from airsenal.ingest.results import make_result_table
from airsenal.ingest.teams import make_team_table
from airsenal.remote.fpl_api import get_fetcher

logger = get_logger(__name__)


def check_clean_db(clean: bool, dbsession: Session) -> bool:
    """
    Delete the database if `clean`, and return whether it now needs to be filled.

    Returns False if there is already data in the database.
    """
    if clean:
        logger.info("Cleaning database...")
        clean_database()
    return database_is_empty(dbsession)


def fill_database(
    fpl_team_id: int | None, seasons: list[str], dbsession: Session
) -> bool:
    """Fill every table of an empty database, returning whether any data was added."""
    with console.status("Creating the database..."):
        seasons = sort_seasons(seasons)
        make_team_table(seasons=seasons, dbsession=dbsession)
        make_fixture_table(seasons=seasons, dbsession=dbsession)
        make_result_table(seasons=seasons, dbsession=dbsession)
        make_fifa_ratings_table(seasons=seasons, dbsession=dbsession)

        make_player_table(seasons=seasons, dbsession=dbsession)
        make_attributes_table(seasons=seasons, dbsession=dbsession)
        make_playerscore_table(seasons=seasons, dbsession=dbsession)

        for season in seasons:
            if season != CURRENT_SEASON:
                fill_player_risks_for_past_season(season, dbsession=dbsession)
        if CURRENT_SEASON in seasons:
            fill_player_risks_from_api(CURRENT_SEASON, dbsession=dbsession)
            if fpl_team_id is None:
                msg = "FPL team ID must be specified in args, config, or env"
                raise ValueError(msg)
            record_initial_squad_transactions(
                fpl_team_id=fpl_team_id, dbsession=dbsession
            )

    logger.info("DONE!")
    return not database_is_empty(dbsession)


def create_database(
    fpl_team_id: int | None,
    clean: bool,
    n_previous_seasons: int,
    include_current_season: bool = True,
) -> None:
    """Create the database, including historical and current-season data."""
    if include_current_season:
        fpl_team_id = fpl_team_id or get_fetcher().FPL_TEAM_ID
    with session_scope() as dbsession:
        continue_setup = check_clean_db(clean, dbsession)
        if continue_setup:
            past = get_past_seasons(n_previous_seasons)
            seasons = [CURRENT_SEASON, *past] if include_current_season else past
            fill_database(fpl_team_id, seasons, dbsession)
        else:
            logger.info(
                "AIrsenal database already exists. "
                "Run 'airsenal db create --clean' to delete and recreate it,\n"
                "or keep the current database and continue to 'airsenal db update'."
            )
