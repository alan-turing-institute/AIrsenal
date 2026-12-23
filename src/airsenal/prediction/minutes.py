"""Estimating how many minutes a player will play."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from airsenal.db.models import Fixture, Player, PlayerScore
from airsenal.db.queries.risks import known_absence_probability
from airsenal.db.queries.scores import get_recent_playerscore_rows, was_available
from airsenal.db.session import get_session
from airsenal.game.season import CURRENT_SEASON, get_previous_season


def get_previous_season_minutes(
    player: Player,
    gameweek: int,
    season: str = CURRENT_SEASON,
    n_matches_to_use: int = 10,
    dbsession: Session | None = None,
) -> list[float]:
    """
    Minutes in each of the player's last matches of the previous season.

    Only includes matches the player was available for, at the team they are at in
    `gameweek` of `season`. Empty if there are none.
    """
    dbsession = get_session(dbsession)
    query = (
        select(PlayerScore.minutes)
        .join(Fixture, PlayerScore.fixture)
        .where(
            PlayerScore.player_id == player.player_id,
            Fixture.season == get_previous_season(season),
            PlayerScore.player_team == player.team(gameweek, season),
            was_available(),
        )
        .order_by(Fixture.gameweek.desc())
        .limit(n_matches_to_use)
    )
    return [float(minutes) for minutes in dbsession.scalars(query)]


def estimate_minutes_from_prev_season(
    player: Player,
    gameweek: int,
    season: str = CURRENT_SEASON,
    n_matches_to_use: int = 10,
    dbsession: Session | None = None,
) -> list[float]:
    """
    Mean minutes in the previous season, or [0] if we have none.

    Only includes matches the player was available for, at their current team.
    """
    minutes = get_previous_season_minutes(
        player, gameweek, season, n_matches_to_use, dbsession=dbsession
    )
    if not minutes:
        # no FPL history / didn't play for current team last season
        return [0]

    # This average can be skewed by increased rotation at the end of the season, when
    # teams don't have anything to play for.
    return [sum(minutes) / len(minutes)]


def get_recent_season_minutes(
    player: Player,
    n_matches_to_use: int,
    season: str = CURRENT_SEASON,
    *,
    last_gameweek: int,
    dbsession: Session | None = None,
) -> list[float]:
    """
    Minutes in each of the last `n_matches_to_use` matches this season, latest first.

    Only includes matches the player was available for, at their current team.
    `last_gameweek` is inclusive.
    """
    rows = get_recent_playerscore_rows(
        player,
        n_matches_to_use,
        season,
        last_gameweek,
        exclude_unavailable=True,
        current_team_only=True,
        dbsession=dbsession,
    )
    return [float(row.minutes) for row in rows]


def get_recent_minutes_for_player(
    player: Player,
    n_matches_to_use: int = 3,
    season: str = CURRENT_SEASON,
    *,
    last_gameweek: int,
    dbsession: Session | None = None,
) -> list[float]:
    """As `get_recent_season_minutes`, adding last season's average if too few."""
    dbsession = get_session(dbsession)
    minutes = get_recent_season_minutes(
        player,
        n_matches_to_use,
        season,
        last_gameweek=last_gameweek,
        dbsession=dbsession,
    )

    if len(minutes) < n_matches_to_use:
        minutes += estimate_minutes_from_prev_season(
            player, gameweek=last_gameweek, season=season, dbsession=dbsession
        )
    return minutes or [0.0]


def is_absent(
    player: Player,
    root_gameweek: int,
    fixture_gameweek: int,
    season: str,
    dbsession: Session | None = None,
) -> bool:
    """
    Whether this player is known to be unavailable for a gameweek.

    That is, injured or suspended at `root_gameweek` and not expected back by
    `fixture_gameweek`, or missing all of `fixture_gameweek` for a reason known in
    advance (see `known_absence_probability`). The database has these for every season:
    from the FPL API for the current season, and from the daily attributes history and
    scraped absences for past ones.

    A minutes model that ignores this will predict minutes for unavailable players.
    """
    return (
        player.is_injured_or_suspended(season, root_gameweek, fixture_gameweek)
        or known_absence_probability(
            player, fixture_gameweek, season, dbsession=dbsession
        )
        == 1
    )
