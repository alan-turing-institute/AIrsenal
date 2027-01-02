"""
Predicts minutes from recent matches, and the chance a player is available.

See docs/minutes-models.md for how well it does, and what else was tried.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from sqlalchemy.orm import Session

from airsenal.core.logging import get_logger
from airsenal.db.queries.risks import known_absence_probability
from airsenal.game.suspensions import one_yellow_from_suspension
from airsenal.prediction.minutes_models.availability import (
    AvailabilityModel,
    AvailabilityStatus,
    PastMatch,
    fit_availability,
    get_status,
)
from airsenal.prediction.minutes_models.history import MinutesFeatures, MinutesHistory
from airsenal.prediction.minutes_models.usual_minutes import (
    NewPlayerModel,
    fit_new_players,
    weight_matches,
)
from airsenal.prediction.protocols import MinutesDistribution, MinutesRequest

logger = get_logger(__name__)


@dataclass(frozen=True)
class WeightedMinutesConfig:
    """
    Settings that are chosen rather than fitted.

    `tools/tune_minutes_model.py` compares values of them.
    """

    # How many recent matches to use. See `weight_matches` for these three.
    n_matches: int = 20
    recency: float = 0.85
    last_season_weight: float = 0.3
    # How many gameweeks to fit the availability for. Later ones use the last of them.
    n_gameweeks_ahead: int = 4
    # How much to shrink the coefficients of the two regressions.
    availability_penalty: float = 1.0
    new_player_penalty: float = 0.002


class WeightedMinutesModel:
    """
    Predicts that a player will repeat the minutes of a recent match, or not play.

    There are two parts:

    1. What they usually play when available (`usual_minutes.py`). Later matches are
       more likely to be repeated. Players with few matches also have an estimate from
       their price.
    2. The chance they are available (`availability.py`), from their injury flag, the
       news, and how many matches they have missed. This is reduced for suspensions and
       absences known in advance.
    """

    def __init__(self, config: WeightedMinutesConfig | None = None) -> None:
        self.config = config or WeightedMinutesConfig()
        self.history: MinutesHistory | None = None
        self.new_players: NewPlayerModel
        self.availability: AvailabilityModel
        self.yellow_cards_per_minute: float

    def fit(
        self, gameweek: int, season: str, dbsession: Session
    ) -> "WeightedMinutesModel":
        self.history = MinutesHistory(gameweek, season, dbsession)
        self.yellow_cards_per_minute = self.history.yellow_cards_per_minute()
        self.new_players = self._fit_new_players(self.history)
        self.availability = fit_availability(
            self._past_matches(self.history),
            n_gameweeks_ahead=self.config.n_gameweeks_ahead,
            penalty=self.config.availability_penalty,
        )
        logger.debug("Fitted %s and %s", self.new_players, self.availability)
        return self

    def predict(self, request: MinutesRequest) -> MinutesDistribution:
        """This only uses matches from before the gameweek the model was fitted for."""
        if self.history is None:
            msg = "The minutes model has not been fitted yet."
            raise RuntimeError(msg)
        player_id, season = request.player.player_id, request.season
        if not self.history.is_in_fpl(player_id, season):
            return MinutesDistribution.uniform([0.0])
        features = self.history.features(player_id, request.root_gameweek, season)
        # For new players, this is only from their price.
        minutes, probabilities = self._usual_minutes(features)

        gameweek = request.fixture_gameweek
        known_absence = known_absence_probability(
            request.player, gameweek, season, dbsession=request.dbsession
        )
        suspended = _suspension_probability(
            features,
            booked=self.yellow_cards_per_minute * float(minutes @ probabilities),
            gameweek=gameweek,
        )
        available = (
            self.availability.predict(features, gameweek)
            * (1 - known_absence)
            * (1 - suspended)
        )
        return MinutesDistribution(
            minutes=(0.0, *minutes.tolist()),
            weights=(1 - available, *(available * probabilities).tolist()),
        )

    def _usual_minutes(
        self, features: MinutesFeatures
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        The minutes a player might play if available, and the probability of each.

        Players with fewer than `n_matches` also have an estimate from their price. For
        new players without any matches, that is all there is.
        """
        n_matches, recency = self.config.n_matches, self.config.recency
        minutes, weights = weight_matches(
            features, n_matches, recency, self.config.last_season_weight
        )
        if len(minutes) < n_matches:
            # The estimate from their price has the weight of one more match.
            price_weights = recency ** len(minutes) * self.new_players.predict(features)
            minutes = np.concatenate([minutes, self.new_players.band_minutes])
            weights = np.concatenate([weights, price_weights])
        return minutes, weights / weights.sum()

    def _fit_new_players(self, history: MinutesHistory) -> NewPlayerModel:
        """
        Fit to the matches of new players who were not injured.

        Everyone looks new at the start of the first season in the database, so that
        season is only used if there is no other.
        """
        matches = [
            (features, minutes)
            for features, results in history.past_predictions(n_gameweeks_ahead=1)
            for _, minutes in results
            if features.is_new
            and get_status(features, features.gameweek) == AvailabilityStatus.FIT
        ]
        really_new = [
            (features, minutes)
            for features, minutes in matches
            if features.season != history.first_season
        ]
        return fit_new_players(
            really_new or matches, penalty=self.config.new_player_penalty
        )

    def _past_matches(self, history: MinutesHistory) -> Iterator[PastMatch]:
        """What the availability is fitted to."""
        for features, results in history.past_predictions(
            self.config.n_gameweeks_ahead
        ):
            minutes, probabilities = self._usual_minutes(features)
            usual_minutes = float(minutes @ probabilities)
            for gameweek, actual_minutes in results:
                yield PastMatch(features, gameweek, usual_minutes, actual_minutes)


def _suspension_probability(
    features: MinutesFeatures, booked: float, gameweek: int
) -> float:
    """
    The chance of missing `gameweek` because of a yellow card in the one before.

    Args:
        booked: The probability of a yellow card in each match.
    """
    n_matches_before = gameweek - features.gameweek
    # The FPL API already gives any suspension for the first gameweek.
    if n_matches_before == 0 or not one_yellow_from_suspension(
        features.n_yellow_cards, gameweek - 1
    ):
        return 0.0
    # If they were booked any earlier, the suspension would be over.
    return booked * (1 - booked) ** (n_matches_before - 1)
