"""The points a player loses to yellow and red cards."""

from sqlalchemy.orm import Session

from airsenal.db.queries.scores import get_player_scores_df
from airsenal.game.scoring import (
    MIN_MINUTES_SHORT,
    points_for_red_card,
    points_for_yellow_card,
)
from airsenal.prediction.point_components.empirical_bayes import FittedMeans, fit_means
from airsenal.prediction.protocols import ComponentRequest

# How many matches at the average to add to each player's own record. Tuned on
# held-out gameweeks; see docs/how-it-works.md.
DEFAULT_CARDS_N_PRIOR = 30


def fit_card_points(
    gameweek: int,
    season: str,
    n_prior: int = DEFAULT_CARDS_N_PRIOR,
    min_minutes: int = 1,
    dbsession: Session | None = None,
) -> FittedMeans:
    """Fit card penalty points model using historical player scores."""
    df = get_player_scores_df(
        min_minutes=min_minutes, gameweek=gameweek, season=season, dbsession=dbsession
    )

    df["card_pts"] = (
        points_for_yellow_card * df["yellow_cards"]
        + points_for_red_card * df["red_cards"]
    )

    return fit_means(df, "card_pts", n_prior=n_prior)


class CardComponent:
    """A player's average points lost to cards, shrunk towards the league average."""

    name = "cards"

    def __init__(self, n_prior: int = DEFAULT_CARDS_N_PRIOR) -> None:
        self.n_prior = n_prior
        self.fitted: FittedMeans | None = None

    def fit(self, gameweek: int, season: str, dbsession: Session) -> "CardComponent":
        self.fitted = fit_card_points(
            gameweek, season, n_prior=self.n_prior, dbsession=dbsession
        )
        return self

    def expected_points(self, request: ComponentRequest) -> float:
        if self.fitted is None:
            msg = "The card component has not been fitted yet."
            raise RuntimeError(msg)
        if request.minutes >= MIN_MINUTES_SHORT:
            return self.fitted.expected_points(request)
        return 0.0
