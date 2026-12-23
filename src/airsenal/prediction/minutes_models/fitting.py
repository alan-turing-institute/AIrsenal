"""
The parts of the weighted minutes model that are fitted to past matches.

These are what each FPL flag means for a player's minutes, and the minutes of players
with few matches to go on.
"""

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import log_softmax, softmax

from airsenal.game.enums import Position
from airsenal.game.suspensions import one_yellow_from_suspension
from airsenal.prediction.minutes_models.history import MinutesHistory, PlayerHistory

FULL_MATCH = 90.0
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
    # How many matches it takes to trust the data on a flag as much as FPL's own chance.
    availability_prior_matches: float = 10.0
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


class Flag(StrEnum):
    """What the FPL API says about whether a player will be available."""

    FIT = "fit"
    CHANCE_75 = "75%"
    CHANCE_50 = "50%"
    CHANCE_25 = "25%"
    # with no date given for their return
    OUT = "0%"
    # 0%, but due back by the gameweek being predicted
    RETURNED = "0%, due back"


def _stated_chance(flag: Flag, ahead: int) -> float:
    """
    What to assume about a flag without any data: that the FPL API is right.

    This is relative to a player with no flag. The percentage is for the gameweek being
    predicted from, so a player at 0% has no chance of playing in it, even if they are
    due back.
    """
    if flag == Flag.RETURNED:
        return 0.0 if ahead == 0 else 1.0
    return {
        Flag.FIT: 1.0,
        Flag.CHANCE_75: 0.75,
        Flag.CHANCE_50: 0.5,
        Flag.CHANCE_25: 0.25,
        Flag.OUT: 0.0,
    }[flag]


def get_flag(
    chance: float | None, return_gameweek: float | None, gameweek: int
) -> Flag | None:
    """
    The flag that applies when predicting `gameweek`.

    None if the player is not due back by then, so is certain to miss it.
    """
    if chance is None or chance == 100:
        return Flag.FIT
    if chance > 50:
        return Flag.CHANCE_75
    if return_gameweek is not None and return_gameweek > gameweek:
        return None
    if chance > 25:
        return Flag.CHANCE_50
    if chance > 0:
        return Flag.CHANCE_25
    return Flag.OUT if return_gameweek is None else Flag.RETURNED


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
class Availability:
    """The minutes a player gets, relative to what they'd get if fit."""

    share: float
    # How much less they get after a longer absence. Zero is no difference.
    missed_exponent: float

    def after_missing(self, n_missed: int) -> float:
        """The share for a player who has just missed this many matches in a row."""
        return self.share * (1 + n_missed) ** -self.missed_exponent


@dataclass(frozen=True)
class FittedMinutes:
    """
    What the weighted minutes model learns from past matches.

    `availability` has one value for each gameweek ahead of the one being predicted
    from, starting with that gameweek, and the last value is used for any later ones.
    """

    availability: dict[Flag, tuple[Availability, ...]]
    yellow_cards_per_minute: float
    new_players: NewPlayerModel


def fit_minutes(
    history: MinutesHistory, config: WeightedMinutesConfig
) -> FittedMinutes:
    examples = _past_predictions(history, config)
    new_players = _fit_new_players(examples, config.new_player_penalty)
    return FittedMinutes(
        availability=_fit_availability(examples, new_players, config),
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
                flag = get_flag(player.chance, player.return_gameweek, gameweek)
                if (
                    flag is None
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
                        "flag": flag,
                        "n_missed": player.n_missed,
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
        & (examples["flag"] == Flag.FIT)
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


def _fit_availability(
    examples: pd.DataFrame, new_players: NewPlayerModel, config: WeightedMinutesConfig
) -> dict[Flag, tuple[Availability, ...]]:
    """The minutes players got, relative to what they'd be predicted to get if fit."""
    # The sums needed to fit each flag and number of gameweeks ahead, by `n_missed`.
    sums: dict[Any, pd.DataFrame] = {}
    if not examples.empty:
        features = np.array(examples["features"].tolist())
        from_price = new_players.probabilities(features) @ new_players.minutes
        expected = (
            examples["minutes_from_matches"]
            + examples["price_probability"] * from_price
        )
        products = examples.assign(
            product=expected * examples["actual"], square=expected**2
        )
        sums = {
            (flag, ahead): group.groupby("n_missed")[["product", "square"]].sum()
            for (flag, ahead), group in products.groupby(["flag", "ahead"])
        }
    no_examples = pd.DataFrame({"product": [], "square": []})
    prior_weight = config.availability_prior_matches * FULL_MATCH**2

    def fit(flag: Flag, prior: list[float]) -> tuple[Availability, ...]:
        return tuple(
            _fit_share(sums.get((flag, ahead), no_examples), share, prior_weight)
            for ahead, share in enumerate(prior)
        )

    no_flag = fit(Flag.FIT, [1.0] * config.n_gameweeks_ahead)
    return {
        flag: no_flag
        if flag == Flag.FIT
        else fit(
            flag,
            [_stated_chance(flag, ahead) * x.share for ahead, x in enumerate(no_flag)],
        )
        for flag in Flag
    }


def _fit_share(sums: pd.DataFrame, prior: float, prior_weight: float) -> Availability:
    """
    Fit the availability with the lowest squared error in minutes.

    The priors are a share of `prior`, and that the length of an absence makes no
    difference.

    Args:
        sums: By number of matches missed, the sum of the expected minutes times the
            actual minutes, and of the expected minutes squared.
    """
    n_played = 1 + sums.index.to_numpy(dtype=float)
    product, square = sums["product"].to_numpy(), sums["square"].to_numpy()

    def best_share(exponent: float) -> float:
        decay = n_played**-exponent
        share = (product @ decay + prior_weight * prior) / (
            square @ decay**2 + prior_weight
        )
        return min(1.0, float(share))

    def loss(exponent: float) -> float:
        """The squared error, without the part that is the same for every fit."""
        decay, share = n_played**-exponent, best_share(exponent)
        return float(
            share**2 * (square @ decay**2)
            - 2 * share * (product @ decay)
            + prior_weight * ((share - prior) ** 2 + exponent**2)
        )

    exponent = float(minimize_scalar(loss, bounds=(0, 2), method="bounded").x)
    return Availability(best_share(exponent), exponent)
