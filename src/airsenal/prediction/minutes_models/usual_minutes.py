"""
How long a player usually plays, if they are available.

This is from their recent matches, and from their price if they have few of those.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

from airsenal.prediction.minutes_models.history import MinutesFeatures

# New players are predicted to be in one of four bands: 0, 1-59, 60-79 or 80+ minutes.
# These are the lowest minutes in each.
_BANDS = np.array([0.0, 1.0, 60.0, 80.0])


def weight_matches(
    features: MinutesFeatures, n_matches: int, recency: float, last_season_weight: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    The minutes in a player's last `n_matches` matches, and the weight of each.

    The latest match is first, with a weight of one. Each match before that has
    `recency` times the weight of the one after it. Last season's matches are only used
    if there are too few this season, and are also multiplied by `last_season_weight`.
    """
    this_season = features.this_season[:n_matches]
    last_season = features.last_season[: n_matches - len(this_season)]
    minutes = np.concatenate([this_season, last_season])
    weights = recency ** np.arange(len(minutes), dtype=float)
    weights[len(this_season) :] *= last_season_weight
    return minutes, weights


@dataclass(frozen=True)
class NewPlayerModel:
    """
    Predicts minutes from a player's price, for those with few matches to go on.

    This is a logistic regression for which band of minutes they will be in. Each band
    has a score, and a higher score makes it more likely:

        score = the sum of term x coefficient, with different coefficients for each band
        probability = exp(score) / (the sum of exp(score) for every band)
    """

    # the average minutes that new players got in each band, e.g. (0, 20, 70, 89)
    band_minutes: np.ndarray
    # a row for each band, and a column for each term
    coefficients: np.ndarray

    def predict(self, features: MinutesFeatures) -> np.ndarray:
        """The probability of each band."""
        scores = self.coefficients @ _new_player_terms(features)
        return softmax(scores)


def _new_player_terms(features: MinutesFeatures) -> list[float]:
    """
    The numbers that a new player's minutes are predicted from.

    The price of their competition matters as well as their own. Players at promoted
    teams are cheap, but some of them are still first choice. Prices are logs, as small
    differences matter most between the cheapest players.
    """
    return [
        # the same for everyone, for how common each band is overall
        1.0,
        # whether they joined after the start of the season
        float(features.gameweek > 1),
        # how much more they cost than the cheapest player in their position
        math.log1p(max(0, features.price - features.lowest_price)),
        # how much less they cost than the most expensive one at their team
        math.log1p(features.highest_team_price - features.price),
    ]


def fit_new_players(
    matches: Sequence[tuple[MinutesFeatures, float]], penalty: float
) -> NewPlayerModel:
    """
    Find the coefficients that best explain the minutes of past new players.

    Args:
        matches: What was known about the player before each match, and their minutes.
        penalty: How strongly to keep the coefficients near zero.
    """
    if not matches:
        # Without any data, predict that new players don't play.
        return NewPlayerModel(band_minutes=np.zeros(1), coefficients=np.zeros((1, 4)))

    # a row for each match, and a column for each term
    terms = np.array([_new_player_terms(features) for features, _ in matches])
    minutes = np.array([minutes for _, minutes in matches])
    # which band each match was in, from 0 to 3
    band = np.digitize(minutes, _BANDS) - 1
    # a row for each match, with a 1 in the column of its band and 0 in the others
    in_band = np.eye(len(_BANDS))[band]

    n_coefficients = len(_BANDS) * terms.shape[1]
    fitted = minimize(
        new_player_loss,
        x0=np.zeros(n_coefficients),
        args=(terms, in_band, penalty),
        jac=True,  # `new_player_loss` returns the gradient too
    )

    band_minutes = _BANDS.copy()
    for i in np.unique(band):
        band_minutes[i] = minutes[band == i].mean()
    return NewPlayerModel(
        band_minutes=band_minutes,
        coefficients=fitted.x.reshape(len(_BANDS), -1),
    )


def new_player_loss(
    coefficients: np.ndarray, terms: np.ndarray, in_band: np.ndarray, penalty: float
) -> tuple[float, np.ndarray]:
    """
    How badly the coefficients explain past matches, and the gradient of that.

    This is the log loss, plus a penalty for coefficients that aren't zero.

    Args:
        coefficients: Those for the first band, then the second, and so on, as
            `minimize` needs them in one dimension.
        terms: The value of each term (columns) for each match (rows).
        in_band: 1 for the band (columns) that each match (rows) was in, 0 for others.
    """
    n_matches, n_bands = in_band.shape
    # a row for each match, and a column for each band
    scores = terms @ coefficients.reshape(n_bands, -1).T
    log_probabilities = log_softmax(scores, axis=1)

    # The average of -log(the probability of the band each match was in).
    loss = -(in_band * log_probabilities).sum() / n_matches
    # How much too high each probability is, times the value of each term.
    too_high = np.exp(log_probabilities) - in_band
    gradient = (too_high.T @ terms).ravel() / n_matches
    return (
        float(loss + penalty * (coefficients**2).sum()),
        gradient + 2 * penalty * coefficients,
    )
