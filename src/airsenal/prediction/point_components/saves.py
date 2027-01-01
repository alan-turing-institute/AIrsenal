"""A goalkeeper's points for saves."""

from sqlalchemy.orm import Session

from airsenal.db.queries.scores import get_player_scores_df
from airsenal.game.enums import Position
from airsenal.game.scoring import (
    MAX_MINUTES_MATCH,
    MIN_MINUTES_FULL,
    saves_for_point,
)
from airsenal.prediction.point_components.empirical_bayes import FittedMeans, fit_means
from airsenal.prediction.protocols import ComponentRequest

# How many matches at the average to add to each player's own record. Tuned on
# held-out gameweeks; see docs/how-it-works.md.
DEFAULT_SAVES_N_PRIOR = 30


def fit_save_points(
    gameweek: int,
    season: str,
    n_prior: int = DEFAULT_SAVES_N_PRIOR,
    min_minutes: int = MAX_MINUTES_MATCH,
    dbsession: Session | None = None,
) -> FittedMeans:
    """Fit goalkeeper save points model using historical player scores."""
    df = get_player_scores_df(
        min_minutes=min_minutes,
        position=Position.GKP,
        gameweek=gameweek,
        season=season,
        dbsession=dbsession,
    )

    df["save_pts"] = (df["saves"] / saves_for_point).astype(int)

    return fit_means(df, "save_pts", n_prior=n_prior)


class SaveComponent:
    """
    A goalkeeper's average points from saves (one for every three saves).

    Fitted to full matches only, so the average is only awarded for appearances
    of 60 minutes or more.
    """

    name = "saves"

    def __init__(self, n_prior: int = DEFAULT_SAVES_N_PRIOR) -> None:
        self.n_prior = n_prior
        self.fitted: FittedMeans | None = None

    def fit(self, gameweek: int, season: str, dbsession: Session) -> "SaveComponent":
        self.fitted = fit_save_points(
            gameweek, season, n_prior=self.n_prior, dbsession=dbsession
        )
        return self

    def expected_points(self, request: ComponentRequest) -> float:
        if self.fitted is None:
            msg = "The save component has not been fitted yet."
            raise RuntimeError(msg)
        if request.position != Position.GKP:
            return 0.0
        if request.minutes >= MIN_MINUTES_FULL:
            return self.fitted.expected_points(request)
        return 0.0
