"""Absences known about in advance, from the player_risk table."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from airsenal.db.models import Player, PlayerRisk
from airsenal.db.queries.fixtures import get_fixtures_for_player
from airsenal.db.session import get_session
from airsenal.game.season import CURRENT_SEASON

LOAN_INELIGIBLE = "loan_ineligible"
INTERNATIONAL_DUTY = "international_duty"


def known_absence_probability(
    player: Player,
    gameweek: int,
    season: str = CURRENT_SEASON,
    dbsession: Session | None = None,
) -> float:
    """
    The share of a gameweek's fixtures a player is already known to be missing.

    A loanee only misses the fixture against their parent club, so this is a half if
    they have another one in the same gameweek. Other risks, e.g. being one yellow card
    from a suspension, don't mean the player will miss the gameweek, so are ignored.
    """
    dbsession = get_session(dbsession)
    risks = set(
        dbsession.scalars(
            select(PlayerRisk.property).where(
                PlayerRisk.player_id == player.player_id,
                PlayerRisk.season == season,
                PlayerRisk.gameweek == gameweek,
            )
        )
    )
    if INTERNATIONAL_DUTY in risks:
        return 1.0
    if LOAN_INELIGIBLE in risks:
        n_fixtures = len(
            get_fixtures_for_player(player, [gameweek], season, dbsession=dbsession)
        )
        return 1 / max(n_fixtures, 1)
    return 0.0
