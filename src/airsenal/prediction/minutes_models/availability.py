"""
The share of their usual minutes a player will get, given their injuries and the news.

This is a logistic regression. Everything that matters about a player is a "term" with a
value, e.g. 1 if "knee" is in the news. Each term has a coefficient, fitted to past
matches, and the share is:

    log odds = the sum of value x coefficient
    share = 1 / (1 + exp(-log odds))

There is a worked example and more on the maths in docs/minutes-models.md.
"""

import math
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from airsenal.game.player_news import get_reason, has_left_club
from airsenal.prediction.minutes_models.history import MinutesFeatures


class AvailabilityStatus(StrEnum):
    """
    What the FPL API says about whether a player will be available for a gameweek.

    A player's status can be different for each gameweek being predicted, as it depends
    on whether they are due back by then.
    """

    FIT = "fit"
    CHANCE_75 = "75%"
    CHANCE_50 = "50%"
    CHANCE_25 = "25%"
    # The rest are for players at 0%, but DUE_BACK_LATER includes those at 25% or 50%.
    NO_RETURN_DATE = "0%, no return date"
    # Due back by the gameweek being predicted, so either in it or before it.
    DUE_BACK_NOW = "0%, due back now"
    # due back after the gameweek being predicted
    DUE_BACK_LATER = "0%, due back later"
    # including on loan
    LEFT_CLUB = "0%, left club"


# The news isn't used for the others, as FPL's chance of playing already allows for it.
_STATUSES_USING_NEWS = (
    AvailabilityStatus.NO_RETURN_DATE,
    AvailabilityStatus.DUE_BACK_NOW,
)
# Words that don't say anything about the reason for an absence.
_STOP_WORDS = re.compile(
    r"\b(a|an|and|any|are|as|at|be|been|by|for|from|had|has|have|he|her|his|if|in|into|"
    r"is|it|its|no|not|of|off|on|onwards|or|out|she|that|the|their|them|they|this|to|"
    r"until|was|were|who|will|with)\b"
)


def get_status(features: MinutesFeatures, gameweek: int) -> AvailabilityStatus:
    """The status that applies when predicting `gameweek`."""
    chance, return_gameweek = features.chance, features.return_gameweek
    if chance is None or chance == 100:
        return AvailabilityStatus.FIT
    if chance > 50:
        return AvailabilityStatus.CHANCE_75
    if return_gameweek is not None and return_gameweek > gameweek:
        return AvailabilityStatus.DUE_BACK_LATER
    if chance > 25:
        return AvailabilityStatus.CHANCE_50
    if chance > 0:
        return AvailabilityStatus.CHANCE_25
    if return_gameweek is not None:
        return AvailabilityStatus.DUE_BACK_NOW
    if has_left_club(features.news or ""):
        return AvailabilityStatus.LEFT_CLUB
    return AvailabilityStatus.NO_RETURN_DATE


def _stated_chance(status: AvailabilityStatus, ahead: int) -> float:
    """
    The FPL API's chance of playing, which is what we assume without any data.

    It is for the next gameweek, so players who are due back are only assumed to be fit
    after that. 0% and 100% are never quite certain.
    """
    if status == AvailabilityStatus.DUE_BACK_NOW and ahead > 0:
        return 0.99
    return {
        AvailabilityStatus.FIT: 0.99,
        AvailabilityStatus.CHANCE_75: 0.75,
        AvailabilityStatus.CHANCE_50: 0.5,
        AvailabilityStatus.CHANCE_25: 0.25,
    }.get(status, 0.01)


def news_words(news: str | None) -> list[str]:
    """
    The different words in the news that say why a player is out.

    This leaves out the return date and chance of playing, as the status has those.
    """
    reason = _STOP_WORDS.sub("", get_reason(news or "").lower())
    return sorted(set(re.findall(r"[^\W\d_]{2,}", reason)))


def _status_term(status: AvailabilityStatus, ahead: int) -> str:
    """The name of the term for a status, a number of gameweeks ahead."""
    return f"{status}, {ahead} ahead"


def _get_terms(
    features: MinutesFeatures, status: AvailabilityStatus, ahead: int
) -> dict[str, float]:
    """The name and value of each term for a player. Any others are zero."""
    status_term = _status_term(status, ahead)
    terms = {status_term: 1.0}
    if features.n_missed > 0:
        # the effect of missing one match, then the extra effect of missing more
        terms[f"{status_term}, missed a match"] = 1.0
        terms[f"{status_term}, log matches missed"] = math.log(features.n_missed)
    if status in _STATUSES_USING_NEWS:
        terms |= {f"news: {word}": 1.0 for word in news_words(features.news)}
    return terms


@dataclass(frozen=True)
class AvailabilityModel:
    """
    Predicts a player's minutes, as a share of what they usually play.

    `coefficients` are by the name of the term.
    """

    coefficients: dict[str, float]
    # Any gameweeks further ahead are treated like the last of these.
    n_gameweeks_ahead: int

    def predict(self, features: MinutesFeatures, gameweek: int) -> float:
        """The share of their usual minutes in a match in `gameweek`."""
        status = get_status(features, gameweek)
        if status == AvailabilityStatus.DUE_BACK_LATER:
            return 0.0
        ahead = min(gameweek - features.gameweek, self.n_gameweeks_ahead - 1)
        # Words that were never in past news have no coefficient, so have no effect.
        log_odds = sum(
            value * self.coefficients.get(name, 0.0)
            for name, value in _get_terms(features, status, ahead).items()
        )
        return 1 / (1 + math.exp(-log_odds))


class PastMatch(NamedTuple):
    """A match to fit to, and what was known about the player beforehand."""

    features: MinutesFeatures
    gameweek: int
    usual_minutes: float
    minutes: float


def fit_availability(
    matches: Iterable[PastMatch], n_gameweeks_ahead: int, penalty: float
) -> AvailabilityModel:
    """
    Find the coefficients that best explain the minutes players got in past matches.

    Args:
        matches: Up to `n_gameweeks_ahead` after what is known about the player.
        penalty: How strongly to keep the coefficients near their starting values.
    """
    groups = _group_matches(matches)

    # What we assume without any data: that FPL's chance of playing is right (as log
    # odds), and that nothing else makes a difference.
    start = {}
    for status in AvailabilityStatus:
        for ahead in range(n_gameweeks_ahead):
            chance = _stated_chance(status, ahead)
            start[_status_term(status, ahead)] = math.log(chance / (1 - chance))
    for group in groups:
        for name in group.terms:
            start.setdefault(name, 0.0)

    # The value of each term (columns) for each group of matches (rows).
    values = np.zeros((len(groups), len(start)))
    for row, group in enumerate(groups):
        values[row] = [group.terms.get(name, 0.0) for name in start]

    start_coefficients = np.array(list(start.values()))
    fitted = minimize(
        availability_loss,
        x0=start_coefficients,
        args=(
            values,
            np.array([group.share for group in groups]),
            np.array([group.weight for group in groups]),
            start_coefficients,
            penalty,
        ),
        jac=True,  # `availability_loss` returns the gradient too
        method="L-BFGS-B",
    )
    return AvailabilityModel(
        coefficients=dict(zip(start, fitted.x.tolist(), strict=True)),
        n_gameweeks_ahead=n_gameweeks_ahead,
    )


def availability_loss(
    coefficients: np.ndarray,
    values: np.ndarray,
    shares: np.ndarray,
    weights: np.ndarray,
    start_coefficients: np.ndarray,
    penalty: float,
) -> tuple[float, np.ndarray]:
    """
    How badly the coefficients explain past matches, and the gradient of that.

    This is the log loss, plus a penalty for moving away from the starting values.

    Args:
        values: The value of each term (columns) for each group of matches (rows).
        shares: The share of their usual minutes that players got, for each group.
        weights: How much each group matters.
    """
    log_odds = values @ coefficients
    predicted_shares = expit(log_odds)

    # This is -share * log(predicted) - (1 - share) * log(1 - predicted), simplified.
    losses = np.logaddexp(0, log_odds) - shares * log_odds
    # How much too high each prediction is, times the value of each term.
    gradient = values.T @ (weights * (predicted_shares - shares))
    change = coefficients - start_coefficients
    return (
        float(weights @ losses + penalty * (change**2).sum()),
        gradient + 2 * penalty * change,
    )


class _Group(NamedTuple):
    """Matches where the players had the same terms, so get the same prediction."""

    terms: dict[str, float]
    weight: float
    # the weighted average share of their usual minutes that players got
    share: float


def _group_matches(matches: Iterable[PastMatch]) -> list[_Group]:
    """
    Combine matches with the same terms.

    Fitting to the average of each group gives the same coefficients as fitting to every
    match, but is much faster.
    """
    total_weights: defaultdict[tuple[tuple[str, float], ...], float]
    total_weights = defaultdict(float)
    total_weighted_shares = total_weights.copy()
    for features, gameweek, usual_minutes, minutes in matches:
        status = get_status(features, gameweek)
        # DUE_BACK_LATER is always predicted zero minutes, so doesn't need fitting.
        if status == AvailabilityStatus.DUE_BACK_LATER or usual_minutes == 0:
            continue
        # A wrong share is more minutes for players who usually play more. Squaring it
        # makes the fit similar to minimising the squared error in minutes.
        weight = (usual_minutes / 90) ** 2
        share = minutes / usual_minutes
        terms = _get_terms(features, status, ahead=gameweek - features.gameweek)
        key = tuple(terms.items())
        total_weights[key] += weight
        total_weighted_shares[key] += weight * share
    return [
        _Group(
            terms=dict(key),
            weight=weight,
            # The model can't predict more than one, and trying to makes the
            # coefficients huge.
            share=min(1.0, total_weighted_shares[key] / weight),
        )
        for key, weight in total_weights.items()
    ]
