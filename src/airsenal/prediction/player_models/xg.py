"""A player model fitted to expected goals and assists."""

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from airsenal.core.logging import get_logger
from airsenal.game.enums import Position
from airsenal.prediction.player_models.conjugate import (
    dirichlet_update,
    involvement_from_mean,
)
from airsenal.prediction.player_models.scaling import (
    FloatArray,
    scale_goals_by_minutes,
)
from airsenal.prediction.protocols import (
    PlayerFitData,
    PlayerInvolvement,
    no_expected_goals_message,
)

logger = get_logger(__name__)

# Matches are weighted by exp(-epsilon * years ago). Tuned on 2324, 2425 and 2526 with
# tools/tune_player_time_weighting.py, but has almost no impact.
DEFAULT_XG_PLAYER_EPSILON = 0.2

# How strongly players are pulled towards the mean for their position. Tuned for each
# position on held-out data; see docs/xg-models.md.
DEFAULT_XG_N_GOALS_PRIOR: Mapping[str, int] = {
    str(Position.GKP): 700,
    str(Position.DEF): 15,
    str(Position.MID): 6,
    str(Position.FWD): 60,
}

# The weight given to actual goals and assists, rather than xG and xA, when fitting. A
# small weight beats zero in every season and position (but does not help the team
# model).
DEFAULT_XG_GOAL_WEIGHT = 0.15


@dataclass(frozen=True)
class XGPlayerConfig:
    """
    How a player's share of their team's goals is fitted.

    Args:
        epsilon: Time-weighting decay, per year, or None for no weighting at all.
            Matches a year ago have `exp(-epsilon)` times the weight of matches now.
        n_goals_prior: How many goals' worth of the pooled average to add to each
            player's own record. Larger values pull players with little data more
            strongly towards the average. Either one number for all positions, or
            one per position (the default, as the best values are very different).
        rescale_weights: Rescale each player's time weights to sum to the number
            of matches they count for.
        calibrate: Scale expected goals and assists so that their totals match the
            actual goals and assists in the training data. This makes little
            difference to goals, but FPL awards assists for more than chance-creating
            passes, so uncalibrated expected assists are about 30% too low.
        goal_weight: The weight given to actual goals and assists when fitting,
            rather than expected ones. Zero uses expected goals and assists only,
            and one is equivalent to the conjugate model.
    """

    epsilon: float | None = DEFAULT_XG_PLAYER_EPSILON
    n_goals_prior: int | Mapping[str, int] = field(
        default_factory=lambda: dict(DEFAULT_XG_N_GOALS_PRIOR)
    )
    rescale_weights: bool = True
    calibrate: bool = True
    goal_weight: float = DEFAULT_XG_GOAL_WEIGHT

    def __post_init__(self) -> None:
        if not 0.0 <= self.goal_weight <= 1.0:
            msg = (
                "goal_weight is a mixing weight, so it lives in [0, 1]: "
                f"{self.goal_weight}"
            )
            raise ValueError(msg)

    def prior_for(self, position: str | None) -> int:
        """
        The value of `n_goals_prior` for this position.

        Raises:
            ValueError: `n_goals_prior` is per position and `position` is None
                or not one of them.
        """
        if isinstance(self.n_goals_prior, int):
            return self.n_goals_prior
        if position is None:
            msg = (
                "n_goals_prior is one value per position, and this training "
                "data does not say which position it is about. Pass a single "
                "number instead, or include `position` in the fit data as "
                "`process_player_data` does."
            )
            raise ValueError(msg)
        if position not in self.n_goals_prior:
            msg = (
                f"No n_goals_prior for position {position!r}, only "
                f"{sorted(self.n_goals_prior)}"
            )
            raise ValueError(msg)
        return self.n_goals_prior[position]


class XGPlayerModel:
    """
    Each player's share of their team's goals, estimated from their xG and xA.

    This uses the same Dirichlet update, prior, minutes scaling and time weighting
    as `ConjugatePlayerModel`, but fits to expected goals and assists rather than
    actual ones.

    A small weight (`goal_weight`) is also given to actual goals and assists. For
    players, unlike teams, the combination gives better predictions than either
    alone.

    An advantage of using xG is that matches where the team didn't score are still
    informative. `ConjugatePlayerModel` has to ignore them, which is a fifth to a
    quarter of each team's matches.
    """

    def __init__(self, config: XGPlayerConfig | None = None) -> None:
        self.config = config or XGPlayerConfig()
        self.player_ids: FloatArray | None = None
        self.prior: FloatArray | None = None
        self.posterior: FloatArray | None = None
        self.mean_probabilities: FloatArray | None = None
        # Actual goals per expected goal, and actual assists per expected assist, in
        # the training data. Both are 1.0 when `calibrate` is off.
        self.finishing = 1.0
        self.creation = 1.0

    def fit(self, data: PlayerFitData) -> "XGPlayerModel":
        n_goals_prior = self.config.prior_for(data.get("position"))
        logger.info(
            "Fitting XGPlayerModel for %s with epsilon=%s, n_goals_prior=%s, "
            "calibrate=%s, goal_weight=%s",
            data.get("position", "an unnamed position"),
            self.config.epsilon,
            n_goals_prior,
            self.config.calibrate,
            self.config.goal_weight,
        )
        self.player_ids = data["player_ids"]
        scaled = scale_goals_by_minutes(
            goals=self._involvement_counts(data),
            minutes=data["minutes"],
            time_diff=data.get("time_diff"),
            epsilon=self.config.epsilon,
            rescale_weights=self.config.rescale_weights,
        )
        self.prior, self.posterior, self.mean_probabilities = dirichlet_update(
            scaled, n_goals_prior
        )
        return self

    def _involvement_counts(self, data: PlayerFitData) -> FloatArray:
        """
        The (scoring, assisting, neither) counts to fit to, for each match.

        These have the same shape and meaning as `PlayerFitData["y"]`, but for
        expected goals, so `scale_goals_by_minutes` can be used unchanged. The three
        sum to the team's expected goals in the match. "Neither" can be negative, if
        a player's xG and xA add up to more than their team's xG. It is not clipped,
        so that the total stays correct.

        Matches with no expected goals recorded are set to zero, so that
        `scale_goals_by_minutes` ignores them. This also excludes padding rows,
        which have zero team expected goals (see `features.blank_player_row`).

        Sets `finishing` and `creation` to the calibration factors used.
        """
        missing = [
            key
            for key in ("expected_goals", "expected_assists", "team_expected_goals")
            if key not in data
        ]
        if missing:
            msg = (
                "XGPlayerModel is fitted to expected goals, and the training "
                f"data is missing {', '.join(missing)}. `process_player_data` "
                "provides them."
            )
            raise ValueError(msg)
        expected_goals = np.asarray(data["expected_goals"], dtype=float)
        expected_assists = np.asarray(data["expected_assists"], dtype=float)
        team_expected = np.asarray(data["team_expected_goals"], dtype=float)
        goals = np.asarray(data["y"], dtype=float)

        recorded = (
            np.isfinite(expected_goals)
            & np.isfinite(expected_assists)
            & np.isfinite(team_expected)
            & (team_expected > 0)
        )
        if not recorded.any():
            msg = no_expected_goals_message(
                type(self).__name__, "--player-model conjugate"
            )
            raise ValueError(msg)

        self.finishing, self.creation = self._calibration(data, recorded)
        scoring = self.finishing * np.where(recorded, expected_goals, 0.0)
        assisting = self.creation * np.where(recorded, expected_assists, 0.0)
        total = np.where(recorded, team_expected, 0.0)
        counts = np.stack([scoring, assisting, total - scoring - assisting], axis=2)
        if self.config.goal_weight:
            # Only use actual goals from matches with expected goals recorded, so
            # they don't have a larger effective weight where xG is missing.
            counts = (1.0 - self.config.goal_weight) * counts + (
                self.config.goal_weight * np.where(recorded[..., None], goals, 0.0)
            )
        return counts

    def _calibration(
        self, data: PlayerFitData, recorded: np.ndarray
    ) -> tuple[float, float]:
        """Actual goals per expected goal, and actual assists per expected assist."""
        if not self.config.calibrate:
            return 1.0, 1.0
        goals = np.asarray(data["y"], dtype=float)

        def ratio(actual: np.ndarray, expected: np.ndarray) -> float:
            total = float(np.asarray(expected, dtype=float)[recorded].sum())
            return float(actual[recorded].sum() / total) if total > 0 else 1.0

        return (
            ratio(goals[..., 0], data["expected_goals"]),
            ratio(goals[..., 1], data["expected_assists"]),
        )

    def predict_involvement(self) -> PlayerInvolvement:
        return involvement_from_mean(
            self.player_ids,
            self.mean_probabilities,
            "The xG player model has not been fitted yet.",
        )
