"""Points for defensive contributions, awarded from the 25/26 season."""

import pandas as pd
from sqlalchemy.orm import Session

from airsenal.db.queries.scores import get_player_scores_df
from airsenal.game.enums import Position
from airsenal.game.scoring import (
    MAX_MINUTES_MATCH,
    MIN_MINUTES_FULL,
    MIN_MINUTES_SHORT,
    def_cons_required,
    points_for_def_cons,
)
from airsenal.prediction.point_components.empirical_bayes import (
    FittedMeans,
    fit_means,
    points_by_appearance_length,
)
from airsenal.prediction.protocols import ComponentRequest

# How many matches at the average to add to each player's own record. Tuned on
# held-out gameweeks; see docs/how-it-works.md.
DEFAULT_DEF_CON_N_PRIOR = 5


def fit_def_con(
    gameweek: int,
    season: str,
    n_prior: int = DEFAULT_DEF_CON_N_PRIOR,
    dbsession: Session | None = None,
) -> tuple[FittedMeans, FittedMeans]:
    """Fit defensive contribution points model across positions."""

    def get_def_con_means(min_minutes: int, max_minutes: int) -> FittedMeans:
        dfs = []
        for position in (Position.DEF, Position.MID, Position.FWD):
            df = get_player_scores_df(
                min_minutes=min_minutes,
                max_minutes=max_minutes,
                position=position,
                gameweek=gameweek,
                season=season,
                dbsession=dbsession,
            ).dropna(subset="defensive_contribution")
            df["def_con_pts"] = (
                df["defensive_contribution"] >= def_cons_required[position]
            ).astype(int) * points_for_def_cons
            dfs.append(df)

        return fit_means(
            pd.concat(dfs), "def_con_pts", n_prior=n_prior, prior_by_position=True
        )

    df_90 = get_def_con_means(MIN_MINUTES_FULL, MAX_MINUTES_MATCH)
    df_60 = get_def_con_means(MIN_MINUTES_SHORT, MIN_MINUTES_FULL - 1)

    return (df_90, df_60)


class DefConComponent:
    """
    A player's average points for reaching the defensive contribution threshold.

    Goalkeepers always get zero, as FPL does not award them these points:
    `def_cons_required` sets their threshold out of reach.
    """

    name = "def_con"

    def __init__(self, n_prior: int = DEFAULT_DEF_CON_N_PRIOR) -> None:
        self.n_prior = n_prior
        self.fitted: tuple[FittedMeans, FittedMeans] | None = None

    def fit(self, gameweek: int, season: str, dbsession: Session) -> "DefConComponent":
        self.fitted = fit_def_con(
            gameweek, season, n_prior=self.n_prior, dbsession=dbsession
        )
        return self

    def expected_points(self, request: ComponentRequest) -> float:
        if self.fitted is None:
            msg = "The defensive contribution component has not been fitted yet."
            raise RuntimeError(msg)
        return points_by_appearance_length(self.fitted, request)
