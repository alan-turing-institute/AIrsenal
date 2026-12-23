"""Fill the "player_risk" table from the FPL API's `scout_risks` and past absences."""

from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import delete, or_, select
from sqlalchemy.orm.session import Session

from airsenal.core.data_files import FilePath, absences_file
from airsenal.core.logging import get_logger
from airsenal.db.models import PlayerRisk
from airsenal.db.queries.gameweeks import next_gameweek
from airsenal.db.queries.players import get_player_from_api_id
from airsenal.db.queries.risks import INTERNATIONAL_DUTY, LOAN_INELIGIBLE
from airsenal.db.session import get_session
from airsenal.ingest.absences import resolve_absence_gameweeks
from airsenal.remote.fpl_api import get_fetcher

logger = get_logger(__name__)

MAX_LOAN_ABSENCE_DAYS = 8


def fill_player_risks_from_api(season: str, dbsession: Session | None = None) -> None:
    """
    Record the gameweeks the FPL API says players will miss, for the current season.

    The API removes risks after the gameweek has passed, and can also change future
    ones. So this replaces any rows from the next gameweek onwards, and keeps the
    earlier ones.
    """
    dbsession = get_session(dbsession)
    gameweek = next_gameweek()
    dbsession.execute(
        delete(PlayerRisk).where(
            PlayerRisk.season == season,
            or_(PlayerRisk.gameweek.is_(None), PlayerRisk.gameweek >= gameweek),
        )
    )
    kept = {
        (row.player_id, row.gameweek, row.property)
        for row in dbsession.scalars(
            select(PlayerRisk).where(PlayerRisk.season == season)
        )
    }

    n_added = 0
    for player_api_id, p_summary in get_fetcher().get_player_summary_data().items():
        risks = p_summary.get("scout_risks") or []
        if not risks:
            continue
        player = get_player_from_api_id(player_api_id, dbsession=dbsession)
        if not player:
            logger.warning("RISKS %s No player found with id %s", season, player_api_id)
            continue
        for risk in risks:
            key = (player.player_id, risk.get("gameweek"), risk["property"])
            if key in kept:
                continue
            kept.add(key)
            dbsession.add(
                PlayerRisk(
                    player_id=player.player_id,
                    season=season,
                    gameweek=risk.get("gameweek"),
                    property=risk["property"],
                    notes=risk.get("notes"),
                )
            )
            n_added += 1
    dbsession.commit()
    logger.info("RISKS %s: %s recorded", season, n_added)


def _known_in_advance(row: "pd.Series[Any]") -> str | None:
    """The kind of risk for a row of the absences csv, or None if it was unexpected."""
    if row["details"] == "Called up to national team":
        return INTERNATIONAL_DUTY
    # Longer than this is a player who wasn't registered, rather than a loanee missing
    # the match against their parent club.
    if row["details"] == "No eligibility" and row["days"] <= MAX_LOAN_ABSENCE_DAYS:
        return LOAN_INELIGIBLE
    return None


def fill_player_risks_from_absences(
    season: str, dbsession: Session | None = None, path: FilePath | None = None
) -> None:
    """
    Record the absences in a past season that would have been known in advance.

    That is, players on loan missing the match against their parent club, and call-ups
    to international tournaments such as the Africa Cup of Nations. The FPL API doesn't
    keep its risks for past seasons.
    """
    dbsession = get_session(dbsession)
    path = path if path is not None else absences_file(season)
    if not Path(path).is_file():
        logger.info("No absences file at %s", path)
        return
    absences = pd.read_csv(path, parse_dates=["from", "until"])
    risks: dict[tuple[int, int, str], str] = {}
    for _, row in absences.iterrows():
        kind = _known_in_advance(row)
        if kind is None:
            continue
        resolved = resolve_absence_gameweeks(row, season, dbsession)
        if resolved is None:
            continue
        player, gameweek_from, gameweek_until = resolved
        for gameweek in range(gameweek_from, gameweek_until):
            risks[player.player_id, gameweek, kind] = row["details"]

    dbsession.execute(delete(PlayerRisk).where(PlayerRisk.season == season))
    dbsession.add_all(
        PlayerRisk(
            player_id=player_id,
            season=season,
            gameweek=gameweek,
            property=kind,
            notes=notes,
        )
        for (player_id, gameweek, kind), notes in risks.items()
    )
    dbsession.commit()
    logger.info("RISKS %s: %s recorded", season, len(risks))
