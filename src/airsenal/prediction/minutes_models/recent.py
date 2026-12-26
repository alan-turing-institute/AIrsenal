"""Minutes from a player's recent appearances."""

from dataclasses import dataclass

from sqlalchemy.orm import Session

from airsenal.prediction.minutes import get_recent_minutes_for_player, is_absent
from airsenal.prediction.protocols import (
    MinutesDistribution,
    MinutesRequest,
)


@dataclass(frozen=True)
class RecentMinutesConfig:
    """
    How many recent fixtures to use.

    This is the number of gameweeks being predicted, but at least
    `min_fixtures_behind`, as one or two fixtures are too few to judge how much a
    player is being used.
    """

    min_fixtures_behind: int = 3


class RecentMinutesModel:
    """
    Predicts that a player will repeat the minutes of one of their recent matches.

    Each recent match is treated as equally likely, without modelling whether the
    player will start. It does not account for rotation, so it can overestimate
    minutes at the end of a season, when teams have nothing to play for.

    Players known to be unavailable are always given zero minutes.
    """

    def __init__(self, config: RecentMinutesConfig | None = None) -> None:
        self.config = config or RecentMinutesConfig()

    def fit(
        self,
        gameweek: int,  # noqa: ARG002
        season: str,  # noqa: ARG002
        dbsession: Session,  # noqa: ARG002
    ) -> "RecentMinutesModel":
        """Nothing to fit."""
        return self

    def predict(self, request: MinutesRequest) -> MinutesDistribution:
        if is_absent(
            request.player,
            request.root_gameweek,
            request.fixture_gameweek,
            request.season,
            dbsession=request.dbsession,
        ):
            return MinutesDistribution.uniform([0.0])
        fixtures_behind = max(request.n_gameweeks, self.config.min_fixtures_behind)
        return MinutesDistribution.uniform(
            get_recent_minutes_for_player(
                request.player,
                n_matches_to_use=fixtures_behind,
                season=request.season,
                # only use matches from before the gameweek being predicted from
                last_gameweek=request.root_gameweek - 1,
                dbsession=request.dbsession,
            )
        )
