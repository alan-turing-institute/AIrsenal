"""Recorded player performances."""

from collections.abc import Sequence
from functools import partial
from typing import overload

import pandas as pd
from sqlalchemy import ColumnElement, and_, func, or_, select
from sqlalchemy.orm import Session

from airsenal.core.logging import get_logger
from airsenal.db.models import Fixture, Player, PlayerAttributes, PlayerScore
from airsenal.db.queries.gameweeks import (
    get_last_complete_gameweek_in_db,
    is_future_gameweek,
)
from airsenal.db.session import get_session
from airsenal.game.scoring import MAX_MINUTES_MATCH
from airsenal.game.season import CURRENT_SEASON

logger = get_logger(__name__)


def get_last_complete_gameweek_of_player_scores_in_db(
    season: str = CURRENT_SEASON, dbsession: Session | None = None
) -> int | None:
    """
    The last gameweek where every finished fixture has player scores.

    `get_last_complete_gameweek_in_db` does the same for results. These can differ as
    the two tables are filled separately, so one could succeed and the other fail.
    """
    dbsession = get_session(dbsession)
    scored = (
        select(PlayerScore.id)
        .where(PlayerScore.fixture_id == Fixture.fixture_id)
        .exists()
    )
    first_missing = dbsession.scalars(
        select(Fixture)
        .where(
            Fixture.season == season,
            Fixture.gameweek.is_not(None),
            Fixture.result.has(),
            ~scored,
        )
        .order_by(Fixture.gameweek)
        .limit(1)
    ).first()
    if first_missing is not None and first_missing.gameweek is not None:
        return first_missing.gameweek - 1
    # No scores are missing, so they are as up to date as the results.
    return get_last_complete_gameweek_in_db(season=season, dbsession=dbsession)


@overload
def get_player_scores(
    fixture: Fixture, player: Player, dbsession: Session | None = None
) -> PlayerScore | None: ...


@overload
def get_player_scores(
    fixture: Fixture, player: None = None, dbsession: Session | None = None
) -> list[PlayerScore] | None: ...


@overload
def get_player_scores(
    fixture: None = None, *, player: Player, dbsession: Session | None = None
) -> list[PlayerScore] | None: ...


def get_player_scores(
    fixture: Fixture | None = None,
    player: Player | None = None,
    dbsession: Session | None = None,
) -> list[PlayerScore] | PlayerScore | None:
    """
    Player scores for a fixture, for a player, or for one player in one fixture.

    At least one of `fixture` and `player` is required. If both are given this returns a
    single `PlayerScore` (with an error if there is more than one), otherwise it returns
    a list. If there are no matching rows it returns None, not an empty list.
    """
    dbsession = get_session(dbsession)
    if fixture is None and player is None:
        msg = "At least one of fixture and player must be defined"
        raise ValueError(msg)

    query = select(PlayerScore)
    if fixture is not None:
        query = query.where(PlayerScore.fixture_id == fixture.fixture_id)
    if player is not None:
        query = query.where(PlayerScore.player_id == player.player_id)

    player_scores = list(dbsession.scalars(query).all())
    if not player_scores:
        return None

    if fixture is not None and player is not None:
        if len(player_scores) > 1:
            msg = f"More than one score found for player {player} in fixture {fixture}"
            raise ValueError(msg)
        return player_scores[0]
    return player_scores


def get_player_scores_for_gameweeks(
    gameweeks: Sequence[int], season: str, dbsession: Session | None = None
) -> list[PlayerScore]:
    """Every recorded performance in the given gameweeks of a season."""
    dbsession = get_session(dbsession)
    return list(
        dbsession.scalars(
            select(PlayerScore)
            .join(Fixture, PlayerScore.fixture_id == Fixture.fixture_id)
            .where(Fixture.season == season, Fixture.gameweek.in_(list(gameweeks)))
        ).all()
    )


def get_expected_goals_by_fixture(
    dbsession: Session | None = None,
) -> dict[tuple[int, str], float]:
    """
    Each team's expected goals in each fixture, keyed by (fixture id, team).

    This is the sum of the expected goals of the team's players, as FPL doesn't give a
    value for the team. Fixtures without any expected goals data are not included.
    """
    dbsession = get_session(dbsession)
    rows = dbsession.execute(
        select(
            PlayerScore.fixture_id,
            PlayerScore.player_team,
            func.sum(PlayerScore.expected_goals),
        )
        .where(PlayerScore.expected_goals.isnot(None))
        .group_by(PlayerScore.fixture_id, PlayerScore.player_team)
    ).all()
    return {
        (int(fixture_id), str(team)): float(total)
        for fixture_id, team, total in rows
        if total is not None
    }


def was_available() -> ColumnElement[bool]:
    """
    Whether a score is from a match the player was available for.

    This means they played at least 60 minutes or were not flagged, i.e. had a 100%
    chance of playing or no recorded availability.
    """
    return or_(
        PlayerScore.minutes >= 60,
        PlayerScore.chance_of_playing == 100,
        PlayerScore.chance_of_playing.is_(None),
    )


def get_recent_playerscore_rows(
    player: Player,
    n_matches_to_use: int,
    season: str,
    last_gameweek: int,
    exclude_unavailable: bool = False,
    current_team_only: bool = False,
    dbsession: Session | None = None,
) -> list[PlayerScore]:
    """This player's last `n_matches_to_use` scores, most recent first."""
    dbsession = get_session(dbsession)
    # If asking for gameweeks without results in DB, revert to most recent results.
    last_available_gameweek = get_last_complete_gameweek_in_db(
        season=season, dbsession=dbsession
    )
    if not last_available_gameweek:
        # e.g. before this season has started
        return []

    last_gameweek = min(last_gameweek, last_available_gameweek)

    # get the playerscore rows from the db
    query = (
        select(PlayerScore)
        .join(Fixture, PlayerScore.fixture_id == Fixture.fixture_id)
        .where(
            Fixture.season == season,
            PlayerScore.player_id == player.player_id,
            Fixture.gameweek <= last_gameweek,
        )
    )
    if exclude_unavailable:
        query = query.where(was_available())
    if current_team_only:
        team = player.team(last_gameweek, season)
        query = query.where(PlayerScore.player_team == team)

    return list(
        dbsession.scalars(
            query.order_by(Fixture.gameweek.desc()).limit(n_matches_to_use)
        ).all()
    )


def count_yellow_cards(
    player: Player,
    season: str,
    last_gameweek: int,
    dbsession: Session | None = None,
) -> int:
    """This player's yellow cards in a season, up to and including `last_gameweek`."""
    dbsession = get_session(dbsession)
    total = dbsession.scalar(
        select(func.sum(PlayerScore.yellow_cards))
        .join(Fixture, PlayerScore.fixture_id == Fixture.fixture_id)
        .where(
            Fixture.season == season,
            Fixture.gameweek <= last_gameweek,
            PlayerScore.player_id == player.player_id,
        )
    )
    return int(total or 0)


def get_playerscores_for_player_gameweek(
    player_id: int | str,
    gameweek: int,
    season: str = CURRENT_SEASON,
    dbsession: Session | None = None,
) -> list[PlayerScore]:
    """This player's scores in a gameweek (more than one for a double gameweek)."""
    dbsession = get_session(dbsession)
    return list(
        dbsession.scalars(
            select(PlayerScore)
            .join(Fixture, PlayerScore.fixture_id == Fixture.fixture_id)
            .where(
                Fixture.season == season,
                PlayerScore.player_id == player_id,
                Fixture.gameweek == gameweek,
            )
        ).all()
    )


def get_player_scores_df(
    *,
    min_minutes: int = 0,
    max_minutes: int = MAX_MINUTES_MATCH,
    position: str | None = None,
    gameweek: int,
    season: str,
    dbsession: Session | None = None,
) -> pd.DataFrame:
    """Player scores, filtered by minutes played and position."""
    dbsession = get_session(dbsession)
    query = (
        select(PlayerScore, Fixture.season, Fixture.gameweek, PlayerAttributes.position)
        .where(PlayerScore.minutes >= min_minutes)
        .where(PlayerScore.minutes <= max_minutes)
        .join(Fixture)
        .join(
            PlayerAttributes,
            and_(
                PlayerAttributes.player_id == PlayerScore.player_id,
                PlayerAttributes.season == Fixture.season,
                PlayerAttributes.gameweek == Fixture.gameweek,
            ),
        )
        .order_by(Fixture.season, Fixture.gameweek, PlayerAttributes.player_id)
    )
    if position:
        query = query.where(PlayerAttributes.position == position)

    df = pd.read_sql(query, dbsession.connection())

    is_fut = partial(
        is_future_gameweek, current_season=season, current_gameweek=gameweek
    )
    exclude = df.apply(lambda r: is_fut(r["gameweek"], r["season"]), axis=1)
    return df[~exclude]
