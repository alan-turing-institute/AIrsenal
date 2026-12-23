"""Minutes from recent matches, and the chance a player is available."""

import numpy as np
from sqlalchemy.orm import Session

from airsenal.core.logging import get_logger
from airsenal.db.queries.risks import known_absence_probability
from airsenal.game.suspensions import one_yellow_from_suspension
from airsenal.prediction.minutes_models.availability import get_flag
from airsenal.prediction.minutes_models.fitting import (
    FittedMinutes,
    WeightedMinutesConfig,
    fit_minutes,
    new_player_features,
    weight_matches,
)
from airsenal.prediction.minutes_models.history import MinutesHistory
from airsenal.prediction.protocols import MinutesDistribution, MinutesRequest

logger = get_logger(__name__)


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
        self.history: MinutesHistory | None = None
        self.fitted: FittedMinutes | None = None

    def fit(
        self, gameweek: int, season: str, dbsession: Session
    ) -> "WeightedMinutesModel":
        self.history = MinutesHistory(gameweek, season, dbsession)
        self.fitted = fit_minutes(self.history, self.config)
        logger.debug("Fitted minutes model: %s", self.fitted)
        return self

    def predict(self, request: MinutesRequest) -> MinutesDistribution:
        """This only uses matches from before the gameweek the model was fitted for."""
        if self.history is None or self.fitted is None:
            msg = "The minutes model has not been fitted yet."
            raise RuntimeError(msg)
        player_id, season = request.player.player_id, request.season
        if (player_id, season) not in self.history:
            return MinutesDistribution.uniform([0.0])
        player = self.history.before(player_id, request.root_gameweek, season)
        ahead = request.fixture_gameweek - request.root_gameweek

        flag = get_flag(
            player.chance,
            player.return_gameweek,
            player.news,
            request.fixture_gameweek,
        )
        if flag is None:
            return MinutesDistribution.uniform([0.0])
        available = self.fitted.availability.predict(
            flag, ahead, player.n_missed, player.news
        )
        available *= 1 - known_absence_probability(
            request.player,
            request.fixture_gameweek,
            season,
            dbsession=request.dbsession,
        )

        minutes, probabilities = weight_matches(player, self.config)
        # anything left is for the estimate from their price
        new_players = self.fitted.new_players
        from_price = new_players.probabilities(
            np.array(new_player_features(player, request.root_gameweek))
        )
        minutes = np.concatenate([minutes, new_players.minutes])
        probabilities = np.concatenate(
            [probabilities, max(0.0, 1 - probabilities.sum()) * from_price]
        )
        booked = self.fitted.yellow_cards_per_minute * float(minutes @ probabilities)
        available *= 1 - _suspension_probability(
            player.n_yellow_cards,
            min(1.0, booked),
            request.fixture_gameweek,
            ahead,
        )
        return MinutesDistribution(
            minutes=(0.0, *minutes.tolist()),
            weights=(1 - available, *(available * probabilities).tolist()),
        )


def _suspension_probability(
    n_yellow_cards: int, booked: float, gameweek: int, ahead: int
) -> float:
    """
    The chance of missing `gameweek` because of a yellow card in the one before.

    Args:
        booked: The probability of a yellow card in each match.
        ahead: How many gameweeks after the one being predicted from. If zero, any
            suspension is already known.
    """
    if ahead < 1 or not one_yellow_from_suspension(n_yellow_cards, gameweek - 1):
        return 0.0
    # a yellow card before then would mean the suspension was over
    return booked * (1 - booked) ** (ahead - 1)
