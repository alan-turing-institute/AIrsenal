"""Predicted points as a sum of components, from a team, player and minutes model."""

from functools import partial

import numpy as np
import pandas as pd

from airsenal.core.logging import get_logger
from airsenal.db.queries.fixtures import get_fixtures_for_gameweeks
from airsenal.game.scoring import MAX_GOALS
from airsenal.prediction.minutes_models import build_minutes_model
from airsenal.prediction.player_models import build_player_model
from airsenal.prediction.player_models.fitting import get_all_fitted_player_data
from airsenal.prediction.point_components import PointsConfig
from airsenal.prediction.protocols import (
    ComponentRequest,
    InvolvementShare,
    MinutesDistribution,
    MinutesModel,
    MinutesRequest,
    PlayerModel,
    PointComponent,
    PointsFitRequest,
    PointsPrediction,
    PointsRequest,
    ScorelineTeamModel,
)
from airsenal.prediction.team_models import build_team_model
from airsenal.prediction.team_models.fitting import (
    get_fitted_team_model,
    get_goal_probabilities_for_fixtures,
)

logger = get_logger(__name__)


def describe_component(component: object) -> str:
    """
    The name of one part of the points model, for a run's record of its settings.

    A part that wraps another model can define its own `describe_component`
    method, so that the wrapped model is named too (as `PoissonScorelines` does).
    Parts without that method are described by their class name.
    """
    describe = getattr(component, "describe_component", None)
    return describe() if callable(describe) else type(component).__name__


class ComponentPointsModel:
    """
    Predicted points as a sum of components, the default points model.

    It has four pluggable parts: a team model for how many goals each side
    scores, a player model for each player's share of those goals, a minutes model
    for how long they play, and the components that turn all of that into points.

    The team model predicts goals rather than points, so it is not a component
    itself. The components receive its predictions in a `ComponentRequest`.
    """

    def __init__(
        self,
        team_model: ScorelineTeamModel | None = None,
        player_model: PlayerModel | None = None,
        minutes_model: MinutesModel | None = None,
        components: list[PointComponent] | None = None,
        points: PointsConfig | None = None,
    ) -> None:
        if components is not None and points is not None:
            msg = (
                "Pass components or a PointsConfig to choose them, not both: "
                "a config that is ignored is worse than one that is refused"
            )
            raise ValueError(msg)
        self.team_model = team_model if team_model is not None else build_team_model()
        self.player_model = (
            player_model if player_model is not None else build_player_model()
        )
        self.minutes_model = (
            minutes_model if minutes_model is not None else build_minutes_model()
        )
        self.points = points if points is not None else PointsConfig()
        self.components = components
        self.fitted: _FittedComponents | None = None

    def describe(self) -> dict[str, str]:
        """The parts this was built from, for a replay's record of its run."""
        return {
            "points_model": type(self).__name__,
            "team_model": describe_component(self.team_model),
            "player_model": describe_component(self.player_model),
            "minutes_model": describe_component(self.minutes_model),
        }

    def fit(self, request: PointsFitRequest) -> "ComponentPointsModel":
        """
        Fit every part, using only data from before the first gameweek of the window.

        The players to predict are those in the game at that gameweek.
        """
        root_gameweek = min(request.gameweeks)
        team_model = get_fitted_team_model(
            season=request.season,
            gameweek=root_gameweek,
            dbsession=request.dbsession,
            model=self.team_model,
        )
        self.minutes_model.fit(root_gameweek, request.season, request.dbsession)
        logger.info("Calculating fixture score probabilities...")
        fixtures = get_fixtures_for_gameweeks(
            request.gameweeks, season=request.season, dbsession=request.dbsession
        )
        components = [
            component.fit(root_gameweek, request.season, request.dbsession)
            for component in (
                self.components
                if self.components is not None
                else self.points.components()
            )
        ]
        logger.info("Predicting %s", ", ".join(c.name for c in components))
        self.fitted = _FittedComponents(
            goal_probabilities=get_goal_probabilities_for_fixtures(
                fixtures, team_model, max_goals=MAX_GOALS
            ),
            involvement=get_all_fitted_player_data(
                root_gameweek,
                request.season,
                model=self.player_model,
                dbsession=request.dbsession,
            ),
            components=components,
            n_gameweeks=len(request.gameweeks),
        )
        return self

    def predict(self, request: PointsRequest) -> PointsPrediction:
        """Sum every component over the minutes the player might play."""
        if self.fitted is None:
            msg = "The points model has not been fitted yet."
            raise RuntimeError(msg)
        return self.fitted.predict(request, self.minutes_model)


class _FittedComponents:
    """The fitted parts of a `ComponentPointsModel`, and how to predict from them."""

    def __init__(
        self,
        goal_probabilities: dict[int, dict[str, dict[int, float]]],
        involvement: dict[str, pd.DataFrame],
        components: list[PointComponent],
        n_gameweeks: int,
    ) -> None:
        self.goal_probabilities = goal_probabilities
        self.involvement = involvement
        self.components = components
        self.n_gameweeks = n_gameweeks
        # Minutes predictions, cached by (player_id, gameweek). They can differ
        # between gameweeks in the window, e.g. if a player returns from injury,
        # but not between fixtures in the same gameweek.
        self._minutes: dict[tuple[int, int], MinutesDistribution] = {}

    def minutes_for(
        self, request: PointsRequest, minutes_model: MinutesModel, gameweek: int
    ) -> MinutesDistribution:
        key = (request.player.player_id, gameweek)
        if key not in self._minutes:
            self._minutes[key] = minutes_model.predict(
                MinutesRequest(
                    player=request.player,
                    root_gameweek=request.root_gameweek,
                    fixture_gameweek=gameweek,
                    season=request.season,
                    n_gameweeks=self.n_gameweeks,
                    dbsession=request.dbsession,
                )
            )
        return self._minutes[key]

    def predict(
        self, request: PointsRequest, minutes_model: MinutesModel
    ) -> PointsPrediction:
        player = request.player
        gameweek = request.fixture.gameweek
        if gameweek is None:
            msg = f"Fixture {request.fixture} has no gameweek to predict for"
            raise ValueError(msg)

        team = player.team(request.root_gameweek, request.season)
        position = player.position(request.season)
        if position is None or team is None:
            msg = (
                f"Player {player} has missing team or position for season "
                f"{request.season}"
            )
            raise ValueError(msg)

        involvement = self.involvement[position].loc[player.player_id]
        if not isinstance(involvement, pd.Series):
            msg = f"involvement for {player} is not a Series, but {type(involvement)}"
            raise RuntimeError(msg)

        shares = InvolvementShare(
            prob_score=float(involvement["prob_score"]),
            prob_assist=float(involvement["prob_assist"]),
        )

        minutes = self.minutes_for(request, minutes_model, gameweek)
        if minutes.expected_minutes == 0.0:
            # A player who is not expected to play scores zero from every
            # component. The minutes model accounts for injuries.
            return PointsPrediction(
                expected_points=0.0,
                expected_minutes=0.0,
                involvement=shares,
                components={component.name: 0.0 for component in self.components},
            )

        is_home = request.fixture.home_team == team
        opponent = request.fixture.away_team if is_home else request.fixture.home_team
        fixture_probabilities = self.goal_probabilities[request.fixture.fixture_id]

        def points_from(component: PointComponent, mins: float) -> float:
            """One component's points, for one number of minutes played."""
            return component.expected_points(
                ComponentRequest(
                    player_id=player.player_id,
                    position=position,
                    minutes=mins,
                    team_score_probability=fixture_probabilities[team],
                    team_concede_probability=fixture_probabilities[opponent],
                    prob_score=shares.prob_score,
                    prob_assist=shares.prob_assist,
                )
            )

        # Each component's expected points, averaged over the possible minutes.
        # Expectations are additive, so these always sum to the predicted total.
        components = {
            component.name: minutes.expectation(partial(points_from, component))
            for component in self.components
        }
        points = sum(components.values())
        if np.isnan(points):
            msg = f"nan points for {player} {request.fixture}"
            raise ValueError(msg)
        return PointsPrediction(
            expected_points=points,
            expected_minutes=minutes.expected_minutes,
            involvement=shares,
            components=components,
        )
