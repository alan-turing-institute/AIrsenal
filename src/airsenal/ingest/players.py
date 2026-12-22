"""Fill the "player" table from this season's FPL API and past seasons' files."""

import json

from sqlalchemy import select
from sqlalchemy.orm.session import Session

from airsenal.core.console import track
from airsenal.core.data_files import FilePath, data_file
from airsenal.core.logging import get_logger
from airsenal.db.models import Player, PlayerMapping
from airsenal.db.session import get_session
from airsenal.game.enums import Position
from airsenal.game.mappings import positions
from airsenal.game.season import CURRENT_SEASON, default_seasons, sort_seasons
from airsenal.ingest.player_mappings import (
    add_mappings,
    make_player_mappings_table,
)
from airsenal.remote.fpl_api import get_fetcher

logger = get_logger(__name__)


def find_player_in_table(
    name: str, dbsession: Session, opta_code: str | None = None
) -> Player | None:
    """
    Find a player already in the table by opta code, name, or a known alias.

    A name or alias does not match if both players have an opta code and they are
    different, as they are two players with the same name (e.g. the two Ben Davies in
    20/21).
    """
    # look for an opta code match
    if opta_code and (
        player := dbsession.scalars(
            select(Player).where(Player.opta_code == opta_code).limit(1)
        ).first()
    ):
        return player

    # look for an exact name match
    player = dbsession.scalars(
        select(Player).where(Player.name == name).limit(1)
    ).first()

    # look for an alternative name
    if player is None and (
        mapping := dbsession.scalars(
            select(PlayerMapping).where(PlayerMapping.alt_name == name).limit(1)
        ).first()
    ):
        player = dbsession.scalars(
            select(Player).where(Player.player_id == mapping.player_id).limit(1)
        ).first()

    if player and opta_code and player.opta_code and player.opta_code != opta_code:
        return None
    return player


def add_alternative_name(player: Player, name: str, dbsession: Session) -> None:
    """Record `name` as another name for `player`, unless it is already known."""
    if name == player.name:
        return
    known = dbsession.scalars(
        select(PlayerMapping).where(
            PlayerMapping.player_id == player.player_id,
            PlayerMapping.alt_name == name,
        )
    ).first()
    if known is None:
        mapping = PlayerMapping()
        mapping.player_id = player.player_id
        mapping.alt_name = name
        dbsession.add(mapping)
        dbsession.commit()


def fill_player_table_from_file(
    filename: FilePath, season: str, dbsession: Session
) -> None:
    """
    Add a season's players from its packaged JSON file.

    If a player is already in the table with a different name, this season's name is
    added as an alternative, because it is also used in the season's other files.
    """
    with open(filename) as f:
        jplayers = json.load(f)
    for jp in track(jplayers, description=f"PLAYERS {season}"):
        if jp.get("position") == "MNG":
            logger.info("Skipping manager %s in season %s", jp["name"], season)
            continue
        name = jp["name"]
        opta_code = jp.get("opta_code")
        p = find_player_in_table(name, dbsession, opta_code=opta_code)
        if p:
            add_alternative_name(p, name, dbsession)
        else:
            p = Player()
            p.name = name
            p.opta_code = opta_code
            dbsession.add(p)
            dbsession.commit()
            add_mappings(p, dbsession=dbsession)
    dbsession.commit()


def fill_player_table_from_api(season: str, dbsession: Session) -> None:
    """Add the current season's players from the FPL API."""
    fetcher = get_fetcher()
    pd = fetcher.get_player_summary_data()

    for k, v in track(pd.items(), description=f"PLAYERS {season}"):
        if positions.get(v["element_type"]) not in Position:
            logger.info("Skipping manager %s in season %s", v["web_name"], season)
            continue
        p = Player()
        p.fpl_api_id = k
        first_name = v["first_name"]
        second_name = v["second_name"]
        name = f"{first_name} {second_name}"
        display_name = v.get("web_name")

        p.name = name
        p.display_name = display_name
        p.opta_code = v["opta_code"]
        dbsession.add(p)
    dbsession.commit()


def make_init_player_table(season: str, dbsession: Session | None = None) -> None:
    """
    Add the most recent season's players.

    This is done before adding older seasons so that the player table has each player's
    most recent name, with any others saved as alternatives.
    """
    dbsession = get_session(dbsession)
    if season == CURRENT_SEASON:
        # current season - use API
        fill_player_table_from_api(CURRENT_SEASON, dbsession)
    else:
        fill_player_table_from_file(
            data_file(f"player_summary_{season}.json"), season, dbsession
        )


def make_remaining_player_table(
    seasons: list[str] | None = None, dbsession: Session | None = None
) -> None:
    """Add players from older seasons who are not in the most recent one already."""
    dbsession = get_session(dbsession)
    for season in seasons or []:
        fill_player_table_from_file(
            data_file(f"player_summary_{season}.json"), season, dbsession
        )


def make_player_table(
    seasons: list[str] | None = None, dbsession: Session | None = None
) -> None:
    dbsession = get_session(dbsession)
    if not seasons:
        seasons = default_seasons()
    seasons = sort_seasons(seasons)
    make_init_player_table(season=seasons[0], dbsession=dbsession)
    make_player_mappings_table(dbsession=dbsession)
    make_remaining_player_table(seasons=seasons[1:], dbsession=dbsession)
