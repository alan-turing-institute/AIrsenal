"""Bonus points, predicted from a shrunk average of a player's past bonuses."""

from sqlalchemy.orm import Session

from airsenal.db.queries.scores import get_player_scores_df
from airsenal.game.scoring import (
    MAX_MINUTES_MATCH,
    MIN_MINUTES_FULL,
    MIN_MINUTES_SHORT,
)
from airsenal.prediction.point_components.empirical_bayes import (
    FittedMeans,
    fit_means,
    points_by_appearance_length,
)
from airsenal.prediction.protocols import ComponentRequest

# How many matches at the average to add to each player's own record. Tuned on
# held-out gameweeks; see docs/how-it-works.md.
DEFAULT_BONUS_N_PRIOR = 30


def fit_bonus_points(
    gameweek: int,
    season: str,
    n_prior: int = DEFAULT_BONUS_N_PRIOR,
    dbsession: Session | None = None,
) -> tuple[FittedMeans, FittedMeans]:
    """Fit bonus points model using historical player scores."""

    def get_bonus_means(min_minutes: int, max_minutes: int) -> FittedMeans:
        df = get_player_scores_df(
            min_minutes=min_minutes,
            max_minutes=max_minutes,
            gameweek=gameweek,
            season=season,
            dbsession=dbsession,
        )
        return fit_means(df, "bonus", n_prior=n_prior, prior_by_position=True)

    df_90 = get_bonus_means(MIN_MINUTES_FULL, MAX_MINUTES_MATCH)
    df_60 = get_bonus_means(MIN_MINUTES_SHORT, MIN_MINUTES_FULL - 1)

    return (df_90, df_60)


class BonusComponent:
    """
    A player's average bonus points, for full and for short appearances.

    The two are averaged separately because players who are only on the pitch
    briefly earn fewer bonus points.
    """

    name = "bonus"

    def __init__(self, n_prior: int = DEFAULT_BONUS_N_PRIOR) -> None:
        self.n_prior = n_prior
        self.fitted: tuple[FittedMeans, FittedMeans] | None = None

    def fit(self, gameweek: int, season: str, dbsession: Session) -> "BonusComponent":
        self.fitted = fit_bonus_points(
            gameweek, season, n_prior=self.n_prior, dbsession=dbsession
        )
        return self

    def expected_points(self, request: ComponentRequest) -> float:
        if self.fitted is None:
            msg = "The bonus component has not been fitted yet."
            raise RuntimeError(msg)
        return points_by_appearance_length(self.fitted, request)
