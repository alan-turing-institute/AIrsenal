"""
The parts of the weighted minutes model that are fitted to past matches.

These are what each FPL flag means for a player's minutes, and the minutes of players
with few matches to go on.
"""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import pandas as pd
from scipy.optimize import minimize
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

    minutes: tuple[float, ...]
    # (n_outcomes, n_features) for the log odds of each outcome. The first is all zeros.
    coefficients: np.ndarray
    # by season and position, in the first gameweek
    lowest_price: dict[tuple[str, str], int]

    def features(
        self, position: str, price: float, *, gameweek: int, season: str
    ) -> list[float]:
        lowest = self.lowest_price.get((season, position), price)
        return [
            1.0,
            float(position == Position.GKP),
            float(np.log1p(max(0.0, price - lowest))),
            # joined after the start of the season
            float(gameweek > 1),
        ]

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        """Shape (n_players, n_outcomes), from features of (n_players, n_features)."""
        return softmax(features @ self.coefficients.T, axis=1)


@dataclass(frozen=True)
class FittedMinutes:
    """
    What the weighted minutes model learns from past matches.

    `availability` is relative to the minutes a player gets when fit. It has one value
    for each gameweek ahead of the one being predicted from, starting with that
    gameweek, and the last value is used for any later ones.
    """

    availability: dict[Flag, tuple[float, ...]]
    yellow_cards_per_minute: float
    new_players: NewPlayerModel


def fit_minutes(
    history: MinutesHistory, config: WeightedMinutesConfig
) -> FittedMinutes:
    examples = _past_predictions(history, config)
    new_players = _fit_new_players(
        examples, history.lowest_prices(), config.new_player_penalty
    )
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
                        "season": season,
                        "root_gameweek": int(root),
                        "ahead": gameweek - int(root),
                        "flag": flag,
                        "position": player.position,
                        "price": player.price,
                        # new to their team, as far as we know
                        "new": len(past_minutes) == 0
                        and season != history.first_season,
                        "minutes_from_matches": past_minutes @ probabilities,
                        "price_probability": 1 - probabilities.sum(),
                        "actual": minutes[i],
                    }
                )
    return pd.DataFrame(rows)


def _fit_new_players(
    examples: pd.DataFrame, lowest_price: dict[tuple[str, str], int], penalty: float
) -> NewPlayerModel:
    """
    Fit a multinomial logistic regression to players with no matches to go on.

    If there haven't been any, they are predicted not to play.
    """
    n_outcomes = len(_OUTCOME_LIMITS) + 1
    nobody = NewPlayerModel((0.0,), np.zeros((1, 4)), lowest_price)
    if examples.empty:
        return nobody
    new = examples[
        examples["new"] & (examples["ahead"] == 0) & (examples["flag"] == Flag.FIT)
    ]
    if new.empty:
        return nobody

    actual = new["actual"].to_numpy(dtype=float)
    outcome = np.digitize(actual, _OUTCOME_LIMITS)
    is_outcome = np.eye(n_outcomes)[outcome]
    features = _features(new, nobody)

    def with_reference(values: np.ndarray) -> np.ndarray:
        """Add the zeros for the first outcome."""
        others = values.reshape(n_outcomes - 1, -1)
        return np.vstack([np.zeros(features.shape[1]), others])

    def loss(values: np.ndarray) -> tuple[float, np.ndarray]:
        log_probabilities = log_softmax(features @ with_reference(values).T, axis=1)
        errors = np.exp(log_probabilities) - is_outcome
        return (
            float(
                -(log_probabilities * is_outcome).sum() / len(new)
                + penalty * (values**2).sum()
            ),
            (errors[:, 1:].T @ features / len(new)).ravel() + 2 * penalty * values,
        )

    fitted = minimize(loss, np.zeros((n_outcomes - 1) * features.shape[1]), jac=True)
    minutes = tuple(
        float(actual[outcome == i].mean()) if (outcome == i).any() else lowest
        for i, lowest in enumerate((0.0, *_OUTCOME_LIMITS))
    )
    return NewPlayerModel(minutes, with_reference(fitted.x), lowest_price)


def _features(examples: pd.DataFrame, model: NewPlayerModel) -> np.ndarray:
    columns = examples[["position", "price", "root_gameweek", "season"]]
    return np.array(
        [
            model.features(position, price, gameweek=gameweek, season=season)
            for position, price, gameweek, season in columns.itertuples(index=False)
        ]
    )


def _fit_availability(
    examples: pd.DataFrame, new_players: NewPlayerModel, config: WeightedMinutesConfig
) -> dict[Flag, tuple[float, ...]]:
    """
    The minutes players got, relative to what they'd be predicted to get if fit.

    This is the multiplier with the lowest squared error for each flag and number of
    gameweeks ahead, with a prior from `_stated_chance`.
    """
    # The sums needed for each multiplier, which are zero for flags without examples.
    products: dict[tuple[Flag, int], float] = {}
    squares: dict[tuple[Flag, int], float] = {}
    if not examples.empty:
        from_price = new_players.probabilities(
            _features(examples, new_players)
        ) @ np.array(new_players.minutes)
        expected = (
            examples["minutes_from_matches"]
            + examples["price_probability"] * from_price
        )
        groups = [examples["flag"], examples["ahead"]]
        products = (expected * examples["actual"]).groupby(groups).sum().to_dict()
        squares = (expected**2).groupby(groups).sum().to_dict()
    prior_weight = config.availability_prior_matches * FULL_MATCH**2

    def multipliers(flag: Flag, prior: list[float]) -> tuple[float, ...]:
        return tuple(
            min(
                1.0,
                (products.get((flag, ahead), 0.0) + prior_weight * value)
                / (squares.get((flag, ahead), 0.0) + prior_weight),
            )
            for ahead, value in enumerate(prior)
        )

    fit = multipliers(Flag.FIT, [1.0] * config.n_gameweeks_ahead)
    return {
        flag: fit
        if flag == Flag.FIT
        else multipliers(
            flag, [_stated_chance(flag, ahead) * x for ahead, x in enumerate(fit)]
        )
        for flag in Flag
    }
