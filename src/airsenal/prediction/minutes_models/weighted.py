"""Minutes from recent matches, and the chance a player is available."""

from dataclasses import dataclass

import numpy as np
from sqlalchemy.orm import Session

from airsenal.core.logging import get_logger
from airsenal.db.queries.risks import known_absence_probability
from airsenal.db.queries.scores import count_yellow_cards
from airsenal.game.suspensions import one_yellow_from_suspension
from airsenal.prediction.minutes import (
    get_previous_season_minutes,
    get_recent_season_minutes,
)
from airsenal.prediction.minutes_models.fitting import (
    FittedMinutes,
    fit_minutes,
    get_flag,
)
from airsenal.prediction.protocols import MinutesDistribution, MinutesRequest

logger = get_logger(__name__)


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


class WeightedMinutesModel:
    """
    Predicts minutes like those in a player's recent matches, if they are available.

    More recent matches have more weight. Players with few matches are also given an
    estimate from their price.

    This is combined with the chance the player is not available: because of an injury
    flag, a suspension, a known absence, or because something happens to them before
    the gameweek being predicted. Those chances are fitted to past matches.
    """

    def __init__(self, config: WeightedMinutesConfig | None = None) -> None:
        self.config = config or WeightedMinutesConfig()
        self.fitted: FittedMinutes | None = None

    def fit(
        self, gameweek: int, season: str, dbsession: Session
    ) -> "WeightedMinutesModel":
        config = self.config
        self.fitted = fit_minutes(
            gameweek,
            season,
            match_weights=self._match_weights,
            n_matches=config.n_matches,
            n_gameweeks_ahead=config.n_gameweeks_ahead,
            availability_prior_matches=config.availability_prior_matches,
            new_player_penalty=config.new_player_penalty,
            dbsession=dbsession,
        )
        logger.debug("Fitted minutes model: %s", self.fitted)
        return self

    def _fitted(self) -> FittedMinutes:
        if self.fitted is None:
            msg = "The minutes model has not been fitted yet."
            raise RuntimeError(msg)
        return self.fitted

    def predict(self, request: MinutesRequest) -> MinutesDistribution:
        available = self._availability(request)
        if available <= 0:
            return MinutesDistribution.uniform([0.0])
        minutes, weights = self._minutes_if_available(request)
        weights = weights / weights.sum()
        available *= 1 - self._suspension_probability(request, float(minutes @ weights))
        return MinutesDistribution(
            minutes=(0.0, *minutes.tolist()),
            weights=(1 - available, *(available * weights).tolist()),
        )

    def _match_weights(self, n_recent: int, n_previous: int) -> np.ndarray:
        """
        The weight of each match, latest first, then of the estimate from their price.

        Args:
            n_recent: The number of matches used from this season.
            n_previous: The number of matches used from last season.
        """
        config = self.config
        n_used = n_recent + n_previous
        weights = config.recency ** np.arange(n_used + 1, dtype=float)
        weights[n_recent:n_used] *= config.last_season_weight
        # the estimate has the weight of one more match, unless there are enough
        return weights if n_used < config.n_matches else weights[:n_used]

    def _minutes_if_available(
        self, request: MinutesRequest
    ) -> tuple[np.ndarray, np.ndarray]:
        """Possible minutes and their relative weights."""
        n_matches = self.config.n_matches
        last_gameweek = request.root_gameweek - 1
        recent = get_recent_season_minutes(
            request.player,
            n_matches,
            request.season,
            last_gameweek=last_gameweek,
            dbsession=request.dbsession,
        )
        n_missing = n_matches - len(recent)
        previous = (
            get_previous_season_minutes(
                request.player,
                last_gameweek,
                request.season,
                n_missing,
                dbsession=request.dbsession,
            )
            if n_missing
            else []
        )
        minutes = np.array(recent + previous)
        weights = self._match_weights(len(recent), len(previous))
        if len(weights) == len(minutes):
            return minutes, weights
        new_minutes, probabilities = self._new_player_minutes(request)
        return (
            np.concatenate([minutes, new_minutes]),
            np.concatenate([weights[:-1], weights[-1] * probabilities]),
        )

    def _new_player_minutes(
        self, request: MinutesRequest
    ) -> tuple[np.ndarray, np.ndarray]:
        """Possible minutes and their probabilities, from the player's price."""
        position = request.player.position(request.season)
        price = request.player.price(request.root_gameweek, request.season)
        if price is None or position is None:
            return np.zeros(1), np.ones(1)
        model = self._fitted().new_players
        features = model.features(
            position,
            price,
            season=request.season,
            joined_late=request.root_gameweek > 1,
        )
        return np.array(model.minutes), model.probabilities(np.array([features]))[0]

    def _suspension_probability(
        self, request: MinutesRequest, expected_minutes: float
    ) -> float:
        """
        The chance of missing the gameweek because of a yellow card in the one before.

        Args:
            expected_minutes: How long the player is expected to play in each match.
        """
        ahead = request.fixture_gameweek - request.root_gameweek
        if ahead < 1:
            # they would already be flagged as unavailable
            return 0.0
        n_yellow_cards = count_yellow_cards(
            request.player,
            request.season,
            request.root_gameweek - 1,
            dbsession=request.dbsession,
        )
        if not one_yellow_from_suspension(n_yellow_cards, request.fixture_gameweek - 1):
            return 0.0
        booked = min(1.0, self._fitted().yellow_cards_per_minute * expected_minutes)
        # a yellow card before then would mean the suspension was over
        return booked * (1 - booked) ** (ahead - 1)

    def _availability(self, request: MinutesRequest) -> float:
        """How available the player is, from 0 to 1."""
        flag = get_flag(
            *request.player.availability(request.root_gameweek, request.season),
            request.fixture_gameweek,
        )
        if flag is None:
            return 0.0
        known = known_absence_probability(
            request.player,
            request.fixture_gameweek,
            request.season,
            dbsession=request.dbsession,
        )
        by_gameweek = self._fitted().availability[flag]
        ahead = request.fixture_gameweek - request.root_gameweek
        return (1 - known) * by_gameweek[min(ahead, len(by_gameweek) - 1)]
