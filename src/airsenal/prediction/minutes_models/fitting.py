"""
Fits the weighted minutes model to past matches.

This works out what could have been predicted for each of them, and from that fits the
availability of flagged players, and the minutes of those with few matches to go on.
"""

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

from airsenal.game.enums import Position
from airsenal.game.suspensions import one_yellow_from_suspension
from airsenal.prediction.minutes_models.availability import (
    AvailabilityModel,
    AvailabilityStatus,
    fit_availability,
    get_status,
)
from airsenal.prediction.minutes_models.history import MinutesHistory, PlayerHistory

# The lowest minutes for each outcome of `NewPlayerModel`, after not playing.
_OUTCOME_LIMITS = (1.0, 60.0, 80.0)


@dataclass(frozen=True)
class WeightedMinutesConfig:
    """
    Settings that are chosen rather than fitted, see docs/minutes-models.md.

    `tools/tune_minutes_model.py` compares values of them.
    """

    # the most recent matches to use, including last season's if there are too few
    n_matches: int = 20
    # the weight of each match relative to the one after it
    recency: float = 0.85
    # An extra weight for last season's matches, as a lot can change over the summer.
    last_season_weight: float = 0.3
    # How many gameweeks to fit the availability for. Later ones use the last value.
    n_gameweeks_ahead: int = 4
    # How many matches it takes to trust the data on a status as much as FPL's chance.
    availability_prior_matches: float = 10.0
    # The same for each word in the news, compared with it making no difference.
    word_prior_matches: float = 1.0
    # shrinks the coefficients that predict a new player's minutes from their price
    new_player_penalty: float = 0.002


def weight_matches(
    history: PlayerHistory, config: WeightedMinutesConfig
) -> tuple[np.ndarray, np.ndarray]:
    """
    The minutes in a player's recent matches, and the probability of repeating each.

    The probabilities sum to less than one if there are fewer than `n_matches`. The
    rest is for the estimate from their price, which has the weight of one more match.
    """
    this_season = history.this_season[: config.n_matches]
    last_season = history.last_season[: config.n_matches - len(this_season)]
    minutes = np.concatenate([this_season, last_season])
    weights = config.recency ** np.arange(len(minutes) + 1, dtype=float)
    weights[len(this_season) : -1] *= config.last_season_weight
    if len(minutes) == config.n_matches:
        weights[-1] = 0.0
    return minutes, weights[:-1] / weights.sum()


@dataclass(frozen=True)
class NewPlayerModel:
    """
    Predicts minutes from a player's price, for those with no matches to go on.

    The outcomes are not playing, playing 1-59 minutes, 60-79 minutes, and 80 or
    more. `minutes` has the average for each.
    """

    minutes: np.ndarray
    # (n_outcomes, n_features) for the log odds of each outcome. The first is all zeros.
    coefficients: np.ndarray

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        """
        The probability of each outcome.

        Args:
            features: From `new_player_features`, for one player or a row for each.
        """
        return softmax(features @ self.coefficients.T, axis=-1)


def new_player_features(player: PlayerHistory, gameweek: int) -> tuple[float, ...]:
    """
    What a new player's minutes are predicted from.

    Their price is compared with their competition for a place, as well as with everyone
    in the position. Otherwise, players at promoted teams are predicted to play too
    little, as they are cheap even if they are first choice.
    """
    return (
        1.0,
        float(player.position == Position.GKP),
        math.log1p(max(0, player.price - player.lowest_price)),
        math.log1p(player.highest_team_price - player.price),
        # joined after the start of the season
        float(gameweek > 1),
    )


@dataclass(frozen=True)
class FittedMinutes:
    """What the weighted minutes model learns from past matches."""

    availability: AvailabilityModel
    yellow_cards_per_minute: float
    new_players: NewPlayerModel


def fit_minutes(
    history: MinutesHistory, config: WeightedMinutesConfig
) -> FittedMinutes:
    examples = _past_predictions(history, config)
    new_players = _fit_new_players(examples, config.new_player_penalty)
    if not examples.empty:
        features = np.array(examples["features"].tolist())
        from_price = new_players.probabilities(features) @ new_players.minutes
        examples["expected"] = (
            examples["minutes_from_matches"]
            + examples["price_probability"] * from_price
        )
    return FittedMinutes(
        availability=fit_availability(
            examples,
            n_gameweeks_ahead=config.n_gameweeks_ahead,
            prior_matches=config.availability_prior_matches,
            word_prior_matches=config.word_prior_matches,
        ),
        yellow_cards_per_minute=history.yellow_cards_per_minute(),
        new_players=new_players,
    )


def _past_predictions(
    history: MinutesHistory, config: WeightedMinutesConfig
) -> pd.DataFrame:
    """
    What could have been predicted for every past performance.

    There is a row for each number of gameweeks ahead it could be predicted from.
    Performances that another part of the model explains are left out: absences known in
    advance, and those of players one yellow card from a suspension.
    """
    rows = []
    for player_id, season, gameweeks, minutes in history.matches():
        aheads = np.arange(config.n_gameweeks_ahead)
        for root in np.unique(gameweeks[:, None] - aheads):
            if root < 1:
                continue
            player = history.before(player_id, int(root), season)
            past_minutes, probabilities = weight_matches(player, config)
            features = new_player_features(player, int(root))
            for i in np.flatnonzero(np.isin(gameweeks - root, aheads)):
                gameweek = int(gameweeks[i])
                status = get_status(
                    player.chance, player.return_gameweek, player.news, gameweek
                )
                if (
                    # assumed to be certain to miss it, so there is nothing to fit
                    status == AvailabilityStatus.DUE_BACK_LATER
                    or (player_id, season, gameweek) in history.known_absences
                    or (
                        gameweek > root
                        and one_yellow_from_suspension(
                            player.n_yellow_cards, gameweek - 1
                        )
                    )
                ):
                    continue
                rows.append(
                    {
                        "ahead": gameweek - int(root),
                        "status": status,
                        "n_missed": player.n_missed,
                        "news": player.news,
                        "features": features,
                        "no_matches": len(past_minutes) == 0,
                        # we don't know who played in the season before
                        "first_season": season == history.first_season,
                        "minutes_from_matches": past_minutes @ probabilities,
                        "price_probability": 1 - probabilities.sum(),
                        "actual": minutes[i],
                    }
                )
    return pd.DataFrame(rows)


def _fit_new_players(examples: pd.DataFrame, penalty: float) -> NewPlayerModel:
    """
    Fit a multinomial logistic regression to players with no matches to go on.

    In the first season in the database that is everyone in gameweek 1, and established
    players play more than new ones, so it is only used if there isn't a later season.
    """
    nobody_plays = NewPlayerModel(np.zeros(1), np.zeros((1, 5)))
    if examples.empty:
        return nobody_plays
    used = examples[
        examples["no_matches"]
        & (examples["ahead"] == 0)
        & (examples["status"] == AvailabilityStatus.FIT)
    ]
    if used.empty:
        return nobody_plays
    if not used["first_season"].all():
        used = used[~used["first_season"]]

    n_outcomes = len(_OUTCOME_LIMITS) + 1
    actual = used["actual"].to_numpy(dtype=float)
    outcome = np.digitize(actual, _OUTCOME_LIMITS)
    is_outcome = np.eye(n_outcomes)[outcome]
    features = np.array(used["features"].tolist())

    def with_reference(values: np.ndarray) -> np.ndarray:
        """Add the zeros for the first outcome."""
        others = values.reshape(n_outcomes - 1, -1)
        return np.vstack([np.zeros(features.shape[1]), others])

    def loss(values: np.ndarray) -> tuple[float, np.ndarray]:
        log_probabilities = log_softmax(features @ with_reference(values).T, axis=1)
        errors = np.exp(log_probabilities) - is_outcome
        return (
            float(
                -(log_probabilities * is_outcome).sum() / len(used)
                + penalty * (values**2).sum()
            ),
            (errors[:, 1:].T @ features / len(used)).ravel() + 2 * penalty * values,
        )

    fitted = minimize(loss, np.zeros((n_outcomes - 1) * features.shape[1]), jac=True)
    minutes = [
        actual[outcome == i].mean() if (outcome == i).any() else lowest
        for i, lowest in enumerate((0.0, *_OUTCOME_LIMITS))
    ]
    return NewPlayerModel(np.array(minutes), with_reference(fitted.x))
