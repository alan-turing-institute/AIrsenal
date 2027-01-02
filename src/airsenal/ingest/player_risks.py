"""
Filling the "player_risk" table.

The FPL API has the current `scout_risks`, and the daily risks history has those it has
since removed. The packaged absences have tournaments, and loans from before the
history started.
"""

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
from airsenal.ingest.players import find_player_in_table
from airsenal.ingest.risks_history import (
    last_risks_before_deadlines,
    load_risks_history,
)
from airsenal.remote.fpl_api import get_fetcher

logger = get_logger(__name__)

MAX_LOAN_ABSENCE_DAYS = 8


RiskKey = tuple[int, int, str]  # player_id, gameweek, property


def _get_risks_from_history(
    season: str, dbsession: Session
) -> tuple[set[int], set[RiskKey]]:
    """The gameweeks the daily risks history covers, and the risks in them."""
    history = load_risks_history(season)
    if history is None:
        return set(), set()
    risks_by_gameweek = last_risks_before_deadlines(history)
    risks = set()
    for gameweek, rows in risks_by_gameweek.items():
        for _, row in rows.iterrows():
            player = find_player_in_table(
                row["player"], dbsession, opta_code=row["opta_code"]
            )
            if player is None:
                logger.warning("RISKS %s No player %s", season, row["player"])
                continue
            risks.add((player.player_id, gameweek, row["property"]))
    return set(risks_by_gameweek), risks


def fill_player_risks_from_api(season: str, dbsession: Session | None = None) -> None:
    """
    Record the gameweeks the FPL API says players will miss, for the current season.

    The API removes risks after the gameweek has passed, and can also change future
    ones. So this replaces any rows from the next gameweek onwards. Earlier gameweeks
    are filled from the daily risks history, and any it doesn't have are kept as they
    are.
    """
    dbsession = get_session(dbsession)
    gameweek = next_gameweek()
    covered, past_risks = _get_risks_from_history(season, dbsession)
    covered = {past for past in covered if past < gameweek}
    dbsession.execute(
        delete(PlayerRisk).where(
            PlayerRisk.season == season,
            or_(
                PlayerRisk.gameweek.is_(None),
                PlayerRisk.gameweek >= gameweek,
                PlayerRisk.gameweek.in_(covered),
            ),
        )
    )
    dbsession.add_all(
        PlayerRisk(player_id=player_id, season=season, gameweek=past, property=kind)
        for player_id, past, kind in past_risks
        if past in covered
    )
    dbsession.flush()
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


def fill_player_risks_for_past_season(
    season: str, dbsession: Session | None = None, path: FilePath | None = None
) -> None:
    """
    Record the absences in a past season that would have been known in advance.

    That is, players on loan missing the match against their parent club, and call-ups
    to international tournaments such as the Africa Cup of Nations. Loans are from the
    daily risks history in the gameweeks it covers, and otherwise from the packaged
    absences. Tournaments are always from the absences, as we don't know if the FPL API
    includes them.
    """
    dbsession = get_session(dbsession)
    covered, past_risks = _get_risks_from_history(season, dbsession)
    risks: dict[RiskKey, str | None] = dict.fromkeys(past_risks)

    path = path if path is not None else absences_file(season)
    if Path(path).is_file():
        absences = pd.read_csv(path, parse_dates=["from", "until"])
    else:
        logger.info("No absences file at %s", path)
        absences = pd.DataFrame()
    for _, row in absences.iterrows():
        kind = _known_in_advance(row)
        if kind is None:
            continue
        resolved = resolve_absence_gameweeks(row, season, dbsession)
        if resolved is None:
            continue
        player, gameweek_from, gameweek_until = resolved
        for gameweek in range(gameweek_from, gameweek_until):
            if kind == LOAN_INELIGIBLE and gameweek in covered:
                continue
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
