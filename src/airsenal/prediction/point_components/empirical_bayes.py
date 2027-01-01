"""Shrinking a player's own history towards the average for their position."""

from dataclasses import dataclass

import pandas as pd

from airsenal.game.scoring import MIN_MINUTES_FULL, MIN_MINUTES_SHORT
from airsenal.prediction.protocols import ComponentRequest


@dataclass(frozen=True)
class FittedMeans:
    """
    Each player's shrunk mean, and the average for each position.

    Args:
        players: Indexed by player id.
        positions: Indexed by position. Used for players who aren't in `players`.
    """

    players: pd.Series
    positions: pd.Series

    def expected_points(self, request: ComponentRequest) -> float:
        """
        The player's own mean, or their position's average if they have no history.

        Zero if there is no data for their position either.
        """
        if request.player_id in self.players.index:
            return float(self.players.loc[request.player_id])
        return float(self.positions.get(request.position, 0.0))


def mean_group_prior(
    df: pd.DataFrame,
    group_col: str,
    mean_col: str,
    n_prior: int,
    prior_by_position: bool = False,
) -> pd.Series:
    """Compute empirical Bayes group means with a prior weight."""
    groups = df.groupby(group_col)[mean_col].agg(["count", "sum"])
    group_counts = groups["count"]
    group_sums = groups["sum"]

    if prior_by_position:
        group_position = (
            df.sort_values(by=["season", "gameweek"])
            .groupby(group_col)["position"]
            .last()
        )
        prior_sum = df.groupby("position")[mean_col].mean() * n_prior
        return (group_sums + prior_sum.loc[group_position].values) / (
            group_counts + n_prior
        )

    overall_prior = n_prior * float(df[mean_col].mean())
    return (group_sums + overall_prior) / (group_counts + n_prior)


def fit_means(
    df: pd.DataFrame, mean_col: str, n_prior: int, prior_by_position: bool = False
) -> FittedMeans:
    """Fit every player's shrunk mean of `mean_col`, and each position's average."""
    return FittedMeans(
        players=mean_group_prior(
            df,
            "player_id",
            mean_col,
            n_prior=n_prior,
            prior_by_position=prior_by_position,
        ),
        positions=df.groupby("position")[mean_col].mean(),
    )


def points_by_appearance_length(
    fitted: tuple[FittedMeans, FittedMeans], request: ComponentRequest
) -> float:
    """
    A player's fitted points for the minutes in `request`.

    `fitted` holds the means for full and for short appearances. Anything shorter
    than a short appearance gets zero.
    """
    if request.minutes >= MIN_MINUTES_FULL:
        return fitted[0].expected_points(request)
    if request.minutes >= MIN_MINUTES_SHORT:
        return fitted[1].expected_points(request)
    return 0.0
