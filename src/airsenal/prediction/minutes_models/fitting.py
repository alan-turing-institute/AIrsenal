"""Fits the parts of the weighted minutes model that come from past seasons."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session

from airsenal.db.models import Fixture, PlayerAttributes, PlayerRisk, PlayerScore
from airsenal.db.queries.risks import INTERNATIONAL_DUTY, LOAN_INELIGIBLE
from airsenal.db.queries.scores import was_available
from airsenal.game.enums import Position
from airsenal.game.season import get_previous_season
from airsenal.game.suspensions import one_yellow_from_suspension

FULL_MATCH = 90.0
# The lowest minutes for each outcome of `NewPlayerModel`, after not playing.
_OUTCOME_LIMITS = (1.0, 60.0, 80.0)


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
    # (n_outcomes - 1, n_features), the log odds of each outcome against not playing
    coefficients: np.ndarray
    # by season and position, in the first gameweek
    lowest_price: dict[tuple[str, str], int]

    def features(
        self, position: str, price: float, *, season: str, joined_late: bool
    ) -> list[float]:
        lowest = self.lowest_price.get((season, position), price)
        return [
            1.0,
            float(position == Position.GKP),
            float(np.log1p(max(0.0, price - lowest))),
            float(joined_late),
        ]

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        """Shape (n_players, n_outcomes), from features of (n_players, n_features)."""
        return softmax(_log_odds(self.coefficients, features), axis=1)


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
    gameweek: int,
    season: str,
    *,
    match_weights: Callable[[int, int], np.ndarray],
    n_matches: int,
    n_gameweeks_ahead: int,
    availability_prior_matches: float,
    new_player_penalty: float,
    dbsession: Session,
) -> FittedMinutes:
    """
    Fit to every season in the database, up to but not including `gameweek`.

    Args:
        match_weights: The weights of a player's matches, latest first, followed by the
            weight of the estimate from their price, given how many matches there are
            from this season and from last season.
        n_gameweeks_ahead: How many gameweeks to fit the availability for.
        availability_prior_matches: How many matches the prior for each availability is
            worth.
        new_player_penalty: How strongly to shrink the new player coefficients to zero.
    """
    scores = _load_scores(gameweek, season, dbsession)
    attributes = _load_attributes(gameweek, season, dbsession)
    examples = _past_predictions(
        scores,
        attributes,
        _load_known_absences(dbsession),
        match_weights,
        n_matches,
        n_gameweeks_ahead,
    )
    new_players = _fit_new_players(examples, attributes, new_player_penalty)
    minutes = scores["minutes"].sum()
    return FittedMinutes(
        availability=_fit_availability(
            examples, new_players, n_gameweeks_ahead, availability_prior_matches
        ),
        yellow_cards_per_minute=(
            float(scores["yellow_cards"].sum() / minutes) if minutes else 0.0
        ),
        new_players=new_players,
    )


def _load_scores(gameweek: int, season: str, dbsession: Session) -> pd.DataFrame:
    """Every performance before `gameweek`, in order."""
    rows = dbsession.execute(
        select(
            PlayerScore.player_id,
            Fixture.season,
            Fixture.gameweek,
            PlayerScore.player_team,
            PlayerScore.minutes,
            PlayerScore.yellow_cards,
            was_available(),
        )
        .join(Fixture, PlayerScore.fixture_id == Fixture.fixture_id)
        .where(
            Fixture.gameweek.is_not(None),
            or_(
                Fixture.season < season,
                and_(Fixture.season == season, Fixture.gameweek < gameweek),
            ),
        )
        .order_by(PlayerScore.player_id, Fixture.season, Fixture.gameweek)
    )
    scores = pd.DataFrame(
        [tuple(row) for row in rows],
        columns=[
            "player_id",
            "season",
            "gameweek",
            "team",
            "minutes",
            "yellow_cards",
            "available",
        ],
    )
    return scores.astype(
        {"minutes": float, "yellow_cards": float, "available": bool}
    ).fillna({"yellow_cards": 0.0})


def _load_attributes(gameweek: int, season: str, dbsession: Session) -> pd.DataFrame:
    """Everyone's team, price and flags, up to and including `gameweek`."""
    rows = dbsession.execute(
        select(
            PlayerAttributes.player_id,
            PlayerAttributes.season,
            PlayerAttributes.gameweek,
            PlayerAttributes.team,
            PlayerAttributes.position,
            PlayerAttributes.price,
            PlayerAttributes.chance_of_playing_next_round,
            PlayerAttributes.return_gameweek,
        )
        .where(
            or_(
                PlayerAttributes.season < season,
                and_(
                    PlayerAttributes.season == season,
                    PlayerAttributes.gameweek <= gameweek,
                ),
            )
        )
        .order_by(
            PlayerAttributes.player_id,
            PlayerAttributes.season,
            PlayerAttributes.gameweek,
        )
    )
    attributes = pd.DataFrame(
        [tuple(row) for row in rows],
        columns=[
            "player_id",
            "season",
            "gameweek",
            "team",
            "position",
            "price",
            "chance",
            "return_gameweek",
        ],
    )
    # pandas changes None to NaN
    for column in ("chance", "return_gameweek"):
        values = attributes[column].astype(object)
        attributes[column] = values.where(values.notna(), None)
    return attributes


def _load_known_absences(dbsession: Session) -> set[tuple[int, str, int]]:
    """The (player_id, season, gameweek) of absences that were known in advance."""
    return {
        (player_id, season, gameweek)
        for player_id, season, gameweek in dbsession.execute(
            select(PlayerRisk.player_id, PlayerRisk.season, PlayerRisk.gameweek).where(
                PlayerRisk.property.in_([INTERNATIONAL_DUTY, LOAN_INELIGIBLE]),
                PlayerRisk.gameweek.is_not(None),
            )
        )
        if gameweek is not None
    }


def _past_predictions(
    scores: pd.DataFrame,
    attributes: pd.DataFrame,
    known_absences: set[tuple[int, str, int]],
    match_weights: Callable[[int, int], np.ndarray],
    n_matches: int,
    n_gameweeks_ahead: int,
) -> pd.DataFrame:
    """
    What could have been predicted for every past performance.

    There is a row for each number of gameweeks ahead it could be predicted from, with
    the minutes from the player's previous matches. Performances that another part of
    the model explains are left out: absences known in advance, and those of players
    one yellow card from a suspension.
    """
    columns: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    for _, group in scores.groupby(["player_id", "season"], sort=False):
        first = group.iloc[0]
        columns[int(first["player_id"]), str(first["season"])] = {
            name: group[name].to_numpy()
            for name in ("gameweek", "team", "minutes", "yellow_cards", "available")
        }
    first_season = scores["season"].min() if len(scores) else ""

    rows = []
    for _, group in attributes.groupby(["player_id", "season"], sort=False):
        first = group.iloc[0]
        player_id, season = int(first["player_id"]), str(first["season"])
        matches = columns.get((player_id, season))
        if matches is None:
            continue
        previous = columns.get((player_id, get_previous_season(season)))
        known = {name: group[name].to_numpy() for name in group.columns}
        gameweeks = matches["gameweek"]
        for root in np.unique(
            np.concatenate([gameweeks - ahead for ahead in range(n_gameweeks_ahead)])
        ):
            if root < 1:
                continue
            now = int(np.abs(known["gameweek"] - root).argmin())
            team = known["team"][int(np.abs(known["gameweek"] - (root - 1)).argmin())]
            recent = matches["minutes"][
                (gameweeks < root) & matches["available"] & (matches["team"] == team)
            ][::-1][:n_matches]
            before = (
                previous["minutes"][previous["available"] & (previous["team"] == team)][
                    ::-1
                ][: n_matches - len(recent)]
                if previous is not None
                else recent[:0]
            )
            weights = match_weights(len(recent), len(before))
            n_used = len(recent) + len(before)
            minutes = np.concatenate([recent, before])
            n_yellow_cards = int(matches["yellow_cards"][gameweeks < root].sum())
            for i in np.flatnonzero(
                (gameweeks >= root) & (gameweeks < root + n_gameweeks_ahead)
            ):
                gameweek = int(gameweeks[i])
                flag = get_flag(
                    known["chance"][now], known["return_gameweek"][now], gameweek
                )
                if (
                    flag is None
                    or (player_id, season, gameweek) in known_absences
                    or (
                        gameweek > root
                        and one_yellow_from_suspension(n_yellow_cards, gameweek - 1)
                    )
                ):
                    continue
                rows.append(
                    (
                        season,
                        int(root),
                        gameweek - int(root),
                        flag,
                        str(known["position"][now]),
                        float(known["price"][now]),
                        n_used,
                        float(weights[:n_used] @ minutes),
                        float(weights[n_used:].sum()),
                        float(weights.sum()),
                        float(matches["minutes"][i]),
                        season == first_season,
                    )
                )
    return pd.DataFrame(
        rows,
        columns=[
            "season",
            "root_gameweek",
            "ahead",
            "flag",
            "position",
            "price",
            "n_used",
            "weighted_minutes",
            "price_weight",
            "total_weight",
            "actual",
            # so we don't know if they played last season
            "first_season",
        ],
    )


def _log_odds(coefficients: np.ndarray, features: np.ndarray) -> np.ndarray:
    """Log odds of each outcome against the first, which are always zero for itself."""
    return np.concatenate(
        [np.zeros((len(features), 1)), features @ coefficients.T], axis=1
    )


def _fit_new_players(
    examples: pd.DataFrame, attributes: pd.DataFrame, penalty: float
) -> NewPlayerModel:
    """
    Fit a multinomial logistic regression to players with no matches to go on.

    If there haven't been any, they are predicted not to play.
    """
    lowest_price = {
        (str(season), str(position)): int(price)
        for season, group in attributes.groupby("season")
        for position, price in group[group["gameweek"] == group["gameweek"].min()]
        .groupby("position")["price"]
        .min()
        .items()
    }
    new = examples[
        (examples["n_used"] == 0)
        & (examples["ahead"] == 0)
        & (examples["flag"] == Flag.FIT)
        & ~examples["first_season"].astype(bool)
    ]
    if new.empty:
        return NewPlayerModel((0.0,), np.zeros((0, 4)), lowest_price)

    n_outcomes = len(_OUTCOME_LIMITS) + 1
    actual = new["actual"].to_numpy(dtype=float)
    outcome = np.digitize(actual, _OUTCOME_LIMITS)
    minutes = tuple(
        float(actual[outcome == i].mean()) if (outcome == i).any() else default
        for i, default in enumerate((0.0, *_OUTCOME_LIMITS))
    )
    unfitted = NewPlayerModel(minutes, np.zeros((n_outcomes - 1, 4)), lowest_price)
    features = _features(new, unfitted)

    def loss(values: np.ndarray) -> tuple[float, np.ndarray]:
        coefficients = values.reshape(n_outcomes - 1, -1)
        log_probabilities = log_softmax(_log_odds(coefficients, features), axis=1)
        errors = np.exp(log_probabilities) - np.eye(n_outcomes)[outcome]
        return (
            float(
                -log_probabilities[np.arange(len(outcome)), outcome].mean()
                + penalty * (values**2).sum()
            ),
            (errors[:, 1:].T @ features / len(outcome)).ravel() + 2 * penalty * values,
        )

    fitted = minimize(loss, np.zeros(unfitted.coefficients.size), jac=True)
    return NewPlayerModel(minutes, fitted.x.reshape(n_outcomes - 1, -1), lowest_price)


def _features(examples: pd.DataFrame, model: NewPlayerModel) -> np.ndarray:
    return np.array(
        [
            model.features(position, price, season=season, joined_late=root > 1)
            for position, price, season, root in zip(
                examples["position"],
                examples["price"],
                examples["season"],
                examples["root_gameweek"],
                strict=True,
            )
        ]
    )


def _fit_availability(
    examples: pd.DataFrame,
    new_players: NewPlayerModel,
    n_gameweeks_ahead: int,
    prior_matches: float,
) -> dict[Flag, tuple[float, ...]]:
    """
    The minutes players got, relative to what they'd be predicted to get if fit.

    This is the multiplier with the lowest squared error for each flag and number of
    gameweeks ahead, with a prior from `_stated_chance`.
    """
    if examples.empty:
        expected = np.zeros(0)
    else:
        estimate = new_players.probabilities(_features(examples, new_players)) @ (
            np.array(new_players.minutes)
        )
        expected = (
            examples["weighted_minutes"].to_numpy()
            + examples["price_weight"].to_numpy() * estimate
        ) / examples["total_weight"].to_numpy()
    actual = examples["actual"].to_numpy(dtype=float)
    prior_weight = prior_matches * FULL_MATCH**2

    def multiplier(flag: Flag, ahead: int, prior: float) -> float:
        used = ((examples["flag"] == flag) & (examples["ahead"] == ahead)).to_numpy(
            dtype=bool
        )
        x, y = expected[used], actual[used]
        value = (x @ y + prior_weight * prior) / (x @ x + prior_weight)
        return float(np.clip(value, 0.0, 1.0))

    fit = tuple(multiplier(Flag.FIT, ahead, 1.0) for ahead in range(n_gameweeks_ahead))
    return {
        Flag.FIT: fit,
        **{
            flag: tuple(
                multiplier(flag, ahead, _stated_chance(flag, ahead) * fit[ahead])
                for ahead in range(n_gameweeks_ahead)
            )
            for flag in Flag
            if flag != Flag.FIT
        },
    }
