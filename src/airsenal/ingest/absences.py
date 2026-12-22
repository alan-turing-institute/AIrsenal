"""
Loading player absences (injuries, suspensions) from the packaged CSV.

Each row gives a date range, which is converted to the first gameweek the player could
have missed, and the gameweek they were back for. These are the same if they didn't
miss any matches.

This is only used for seasons and gameweeks that aren't in the per-day attributes
history. `ingest.attributes_history` is more accurate when it is available, because it
has what the FPL API said at the time, whereas Transfermarkt is updated afterwards.
"""

from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
from sqlalchemy.orm.session import Session

from airsenal.core.console import track
from airsenal.core.data_files import FilePath, absences_file
from airsenal.core.logging import get_logger
from airsenal.db.queries.gameweeks import (
    get_gameweek_by_date,
    get_max_gameweek,
    get_return_gameweek_by_date,
)
from airsenal.db.queries.players import get_player, get_player_by_similar_name
from airsenal.ingest.attributes_history import Availability

if TYPE_CHECKING:
    from datetime import date

    from airsenal.db.models import Player

logger = get_logger(__name__)


def gameweek_returned(
    date_until: "date | None", player: "Player", season: str, dbsession: Session
) -> int:
    """
    The gameweek a player was available again, from the day their absence ended.

    Returns one more than the last gameweek of the season if there is no end date, or it
    is after the last fixture. The packaged files are for finished seasons, so an
    absence with no end date means the player did not return that season.
    """
    end_of_season = get_max_gameweek(season, dbsession=dbsession) + 1
    if date_until is None:
        return end_of_season
    gameweek = get_gameweek_by_date(
        check_date=date_until, season=season, dbsession=dbsession
    )
    if gameweek is None:
        return end_of_season
    return get_return_gameweek_by_date(
        date_until, player.team(gameweek, season), season, dbsession=dbsession
    )


def resolve_absence_gameweeks(
    row: "pd.Series[Any]", season: str, dbsession: Session
) -> "tuple[Player, int, int] | None":
    """
    The player, first gameweek missed and return gameweek for a row of the absences csv.

    Returns:
        None if the player is not in the database, or there is no valid start date.
    """
    # Most names without an exact match are academy players who are never added to
    # FPL. The rest are spelled differently.
    player = get_player(row["player"], dbsession=dbsession)
    if player is None:
        player = get_player_by_similar_name(row["player"], dbsession=dbsession)
    if not player:
        logger.warning("Couldn't find player %s", row["player"])
        return None

    if row["from"] is pd.NaT:
        logger.warning("%s %s has no from date", row["player"], row["details"])
        return None
    date_from = row["from"].date()

    # first check approx gameweek to determine player's team at that time
    gameweek_date = get_gameweek_by_date(
        check_date=date_from, season=season, dbsession=dbsession
    )
    if gameweek_date is None:
        logger.warning(
            "Couldn't find gameweek for %s from date %s", row["player"], date_from
        )
        return None
    team_from = player.team(gameweek_date, season)
    # The first gameweek they could have missed is their team's first match *after* the
    # absence started, so use the day after `date_from`.
    gameweek_from = get_return_gameweek_by_date(
        date_from + timedelta(days=1), team_from, season, dbsession=dbsession
    )

    date_until = None if row["until"] is pd.NaT else row["until"].date()
    gameweek_until = gameweek_returned(date_until, player, season, dbsession=dbsession)
    return player, gameweek_from, gameweek_until


def absence_news(row: "pd.Series[Any]") -> str:
    """The text to use as the player's news for an absence, from its csv row."""
    details = row["details"]
    news = row["reason"] if pd.isna(details) else details
    # `news` is a str100 column
    return str(news)[:100]


def get_availability_from_absences(
    season: str, dbsession: Session, path: FilePath | None = None
) -> dict[tuple[int, int], Availability]:
    """
    Availability per (player id, gameweek), inferred from the packaged absences csv.

    Players have a 0% chance of playing in each gameweek of an absence, and a return
    gameweek. This is the same format as the FPL API's flags, so works with
    `Player.is_injured_or_suspended`.
    """
    logger.info("ABSENCES %s", season)
    if path is None:
        path = absences_file(season)
    if not Path(path).is_file():
        # There is usually no file for the current season, as it hasn't been scraped yet
        logger.info("No absences file at %s", path)
        return {}
    absences = pd.read_csv(path, parse_dates=["from", "until"])

    availability: dict[tuple[int, int], Availability] = {}
    for _, row in track(
        absences.iterrows(), total=absences.shape[0], description=f"ABSENCES {season}"
    ):
        resolved = resolve_absence_gameweeks(row, season, dbsession)
        if resolved is None:
            continue
        player, gameweek_from, gameweek_until = resolved
        news = absence_news(row)
        for gameweek in range(gameweek_from, gameweek_until):
            key = (player.player_id, gameweek)
            existing = availability.get(key)
            existing_until = existing.return_gameweek if existing is not None else None
            # If absences overlap, use the news and return gameweek from the one that
            # ends last.
            if existing_until is not None and existing_until >= gameweek_until:
                continue
            availability[key] = Availability(
                news=news,
                chance_of_playing_next_round=0,
                return_gameweek=gameweek_until,
            )
    return availability
