"""What a prediction model has to provide."""

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NotRequired, Protocol, TypedDict

import numpy as np
from sqlalchemy.orm import Session

from airsenal.db.models import Fixture, Player
from airsenal.game.season import FIRST_SEASON_WITH_EXPECTED_GOALS


class PlayerFitData(TypedDict):
    """
    Everything a player model is fitted to, from `features.process_player_data`.

    One position's players, over the matches in the fitting window. Every player
    has a row for every match, zero-padded where they did not appear, so `y` and
    `minutes` are rectangular and `nplayer`/`nmatch` are their dimensions.
    """

    # The players' position, for hyperparameters that differ by position. Always
    # present unless the caller assembled its own training data.
    position: NotRequired[str]
    # (n_players,) the players these rows are about, sorted
    player_ids: np.ndarray
    nplayer: int
    nmatch: int
    # (n_players, n_matches) minutes played
    minutes: np.ndarray
    # (n_players, n_matches, 3) goal involvements, the last axis being
    # (goals, assists, neither). The three sum to the goals the player's team
    # scored in that match.
    y: np.ndarray
    # (3,) Dirichlet prior concentrations over that same last axis. Must be
    # strictly positive to define a valid Dirichlet distribution.
    alpha: np.ndarray
    # (n_players, n_matches) years between the match and the gameweek being
    # predicted, for a model that weights recent matches more heavily
    time_diff: np.ndarray
    # (n_players, n_matches) the player's expected goals and expected assists in
    # that match, and the total expected goals of their team. `nan` where not
    # recorded. Always present in training data from the database, but models
    # should handle them being missing from data a caller assembled itself.
    expected_goals: NotRequired[np.ndarray]
    expected_assists: NotRequired[np.ndarray]
    team_expected_goals: NotRequired[np.ndarray]


class TeamFitData(TypedDict):
    """
    Everything a team model is fitted to, from `team_models.get_training_data`.

    One entry per past match, so every array here has the same length.
    """

    home_team: np.ndarray
    away_team: np.ndarray
    home_goals: np.ndarray
    away_goals: np.ndarray
    # years between the match and the gameweek being predicted
    time_diff: np.ndarray
    neutral_venue: np.ndarray
    game_weights: np.ndarray
    # FIFA ratings per team name, absent when fitting without them. `add_new_team`
    # uses them for promoted teams, which have no results to fit to.
    team_covariates: NotRequired[dict[str, np.ndarray]]
    # Expected goals for each side of each match, `nan` where not recorded.
    # Always present in training data from the database, but models should handle
    # them being missing from data a caller assembled itself.
    home_expected_goals: NotRequired[np.ndarray]
    away_expected_goals: NotRequired[np.ndarray]


def no_expected_goals_message(model: str, instead: str) -> str:
    """
    The error message for when there are no expected goals to fit a model to.

    Args:
        model: The class that cannot be fitted.
        instead: The flag to select a model fitted to goals instead, which works
            for any season.
    """
    return (
        f"No match in the training data has expected goals recorded, so there "
        f"is nothing to fit {model} to. The FPL API has recorded expected goals "
        f"since season {FIRST_SEASON_WITH_EXPECTED_GOALS}; for a season before "
        f"that, ask for a model fitted to goals instead - `{instead}`."
    )


@dataclass(frozen=True, eq=False)
class PlayerInvolvement:
    """
    Each player's probability of scoring, assisting, or neither, per team goal.

    These are for a full match, so the points calculation scales them by the
    fraction of the match played. The three shares sum to one for each player.

    `eq=False` because the fields are arrays, which can't be compared with `==`.
    """

    # (n_players,) the players these shares are about
    player_ids: np.ndarray
    prob_score: np.ndarray
    prob_assist: np.ndarray
    prob_neither: np.ndarray

    def __post_init__(self) -> None:
        lengths = {
            len(self.player_ids),
            len(self.prob_score),
            len(self.prob_assist),
            len(self.prob_neither),
        }
        if len(lengths) != 1:
            msg = f"Mismatched lengths in a player involvement: {lengths}"
            raise ValueError(msg)
        total = self.prob_score + self.prob_assist + self.prob_neither
        if len(self.player_ids) and not np.allclose(total, 1.0, atol=1e-6):
            worst = int(np.argmax(np.abs(total - 1.0)))
            msg = (
                f"Involvement shares for player {self.player_ids[worst]} sum to "
                f"{total[worst]}, not one"
            )
            raise ValueError(msg)

    def as_dict(self) -> dict[str, np.ndarray]:
        """The columns, for building the frame `fit_player_data` returns."""
        return {
            "player_id": self.player_ids,
            "prob_score": self.prob_score,
            "prob_assist": self.prob_assist,
            "prob_neither": self.prob_neither,
        }


class PlayerModel(Protocol):
    """Predicts how a team's goals are shared out between its players."""

    def fit(self, data: PlayerFitData) -> "PlayerModel":
        """
        Fit to the data, using the hyperparameters given at construction.

        Deliberately takes no `**kwargs`, so passing a hyperparameter the model does
        not have is an error, rather than being silently ignored.
        """
        ...

    def predict_involvement(self) -> PlayerInvolvement:
        """
        Each fitted player's share of scoring, assisting, or neither, for a goal.

        The shares do not have to come from a probabilistic model.
        """
        ...


class TeamModel(Protocol):
    """
    A model of how teams perform, that can be fitted to past results.

    This is the shared interface that `get_fitted_team_model` needs. Predictions
    are defined by its two subclasses: `ScorelineTeamModel` predicts a distribution
    over goal counts, and `ExpectedGoalsTeamModel` only a mean.
    """

    @property
    def teams(self) -> list[str] | None:
        """The teams this model knows about, or None before it is fitted."""
        ...

    def fit(self, training_data: TeamFitData) -> "TeamModel":
        """
        Fit to the data, using the settings given at construction.

        Takes no `**kwargs`: bpl wants its time-weighting arguments at fit time,
        so `DixonColesTeamModel` holds them and passes them on itself.
        """
        ...

    def add_new_team(self, team_name: str, **kwargs: Any) -> None:
        """
        Add a team with no results to fit to, such as a promoted one, to the model.

        Called after `fit`, once per unknown team. `team_covariates` is passed as
        a keyword when fitting with FIFA ratings, and should be ignored by models
        that do not use covariates.
        """
        ...


class ScorelineTeamModel(TeamModel, Protocol):
    """
    A team model that predicts a probability distribution over goal counts.

    Every model in `TEAM_MODELS` must be one of these. The points calculation needs
    the probability of each goal count, not just the mean, e.g. a clean sheet
    depends on the probability that the opponent scores none.
    """

    def predict_score_n_proba(
        self, n: np.ndarray, team: str, opponent: str, home: bool = True, **kwargs: Any
    ) -> np.ndarray:
        """
        The probability of `team` scoring each goal count in `n` against `opponent`.

        Returns an array the same length as `n`. `home` is True if `team` is the
        home side.
        """
        ...

    def predict_outcome_proba(
        self, home_team: Sequence[str], away_team: Sequence[str]
    ) -> dict[str, np.ndarray]:
        """
        Win, draw and loss probabilities for each fixture.

        Keyed "home_win", "draw" and "away_win". `outcome_proba_from_scores`
        implements it for a model whose two goal counts are independent.
        """
        ...


class ExpectedGoalsTeamModel(TeamModel, Protocol):
    """
    A team model that predicts only how many goals a team will score on average.

    For example, a model fitted to xG, which is continuous, does not directly give
    a distribution over goal *counts*. The wrappers in `team_models/scorelines.py`
    turn one of these into a `ScorelineTeamModel`: `PoissonScorelines` uses a Poisson
    distribution, and `ConwayMaxwellScorelines` one with an adjustable spread.
    """

    def predict_expected_goals(
        self, team: str, opponent: str, home: bool = True, **kwargs: Any
    ) -> float:
        """
        How many goals `team` is expected to score against `opponent`.

        `home` is True if `team` is the home side.
        """
        ...


@dataclass(frozen=True)
class MinutesDistribution:
    """
    The minutes a player might play in one fixture, and how likely each is.

    `weights` has one entry per value in `minutes`, and sums to one. For example, a
    model could weight all of a player's recent appearances equally, or give more
    weight to starting than to coming on as a substitute.
    """

    minutes: tuple[float, ...]
    weights: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.minutes:
            msg = "A minutes distribution needs at least one possible value"
            raise ValueError(msg)
        if len(self.minutes) != len(self.weights):
            msg = (
                f"{len(self.minutes)} minutes values but {len(self.weights)} "
                "weights; they have to line up"
            )
            raise ValueError(msg)
        if any(value < 0 for value in self.minutes):
            msg = f"Negative minutes in {self.minutes}"
            raise ValueError(msg)
        if any(weight < 0 for weight in self.weights):
            msg = f"Negative weight in {self.weights}"
            raise ValueError(msg)
        if not math.isclose(sum(self.weights), 1.0, abs_tol=1e-9):
            msg = f"Weights {self.weights} sum to {sum(self.weights)}, not one"
            raise ValueError(msg)

    @classmethod
    def uniform(cls, minutes: Iterable[float]) -> "MinutesDistribution":
        """A distribution where every value in `minutes` is equally likely."""
        values = tuple(float(value) for value in minutes)
        if not values:
            msg = "A minutes distribution needs at least one possible value"
            raise ValueError(msg)
        return cls(minutes=values, weights=(1.0 / len(values),) * len(values))

    @property
    def expected_minutes(self) -> float:
        """The mean number of minutes."""
        return self.expectation(lambda minutes: minutes)

    def expectation(self, quantity: Callable[[float], float]) -> float:
        """The weighted average of `quantity` over the possible minutes."""
        return sum(
            weight * quantity(minutes)
            for minutes, weight in zip(self.minutes, self.weights, strict=True)
        )

    def probability_between(self, low: float, high: float) -> float:
        """The probability that minutes played is in the interval `[low, high)`."""
        return sum(
            weight
            for minutes, weight in zip(self.minutes, self.weights, strict=True)
            if low <= minutes < high
        )


@dataclass(frozen=True, kw_only=True)
class MinutesRequest:
    """
    Everything a minutes model needs to predict one player's minutes.

    `root_gameweek` is the gameweek being predicted *from*: a model must not use
    matches played in it or later. `fixture_gameweek` is the gameweek being
    predicted *for*, which is the same or later.
    """

    player: Player
    root_gameweek: int
    fixture_gameweek: int
    season: str
    # How many gameweeks are being predicted. Models can use this to decide how
    # many past appearances to look at.
    n_gameweeks: int
    dbsession: Session


class MinutesModel(Protocol):
    """Predicts how long a player will be on the pitch."""

    def fit(self, gameweek: int, season: str, dbsession: Session) -> "MinutesModel":
        """
        Fit to everything before `gameweek`, and return self.

        A model with nothing to fit returns itself unchanged.
        """
        ...

    def predict(self, request: MinutesRequest) -> MinutesDistribution:
        """
        The minutes this player might play, and how likely each is.

        Called once per player per gameweek, not once per fixture: anything that
        varies by fixture is handled by the points calculation.
        """
        ...


@dataclass(frozen=True, kw_only=True)
class ComponentRequest:
    """
    Everything a point component needs to predict points for one player and fixture.

    `minutes` is one of the possible values from the minutes model, not its mean.
    Each component is called once per possible value, and the points calculation
    averages the results, so components do not need to know how likely each value
    is.
    """

    player_id: int
    position: str
    minutes: float
    # From the team model: how likely the player's own team is to score each
    # number of goals, and how likely their opponent is to.
    team_score_probability: dict[int, float]
    team_concede_probability: dict[int, float]
    # From the player model: this player's share of one of their team's goals.
    prob_score: float
    prob_assist: float


class PointComponent(Protocol):
    """
    Predicts one part of a player's FPL score, such as bonus points.

    Every component is given the whole `ComponentRequest`, and uses the parts it
    needs. For example, bonus points depend on the player and their minutes, but
    appearance points only on minutes.
    """

    @property
    def name(self) -> str:
        """The component's name, used in configs and score breakdowns."""
        ...

    def fit(self, gameweek: int, season: str, dbsession: Session) -> "PointComponent":
        """
        Fit to everything before `gameweek`, and return self.

        A component with nothing to fit, such as appearance points, returns itself
        unchanged.
        """
        ...

    def expected_points(self, request: ComponentRequest) -> float:
        """How many points this component expects, for one player and fixture."""
        ...


@dataclass(frozen=True, kw_only=True)
class PointsFitRequest:
    """
    The window a points model is fitted for.

    Everything is fitted using only matches from before `min(gameweeks)`, the
    gameweek being predicted *from*, including when predicting fixtures later in
    the window.
    """

    gameweeks: list[int]
    season: str
    dbsession: Session


@dataclass(frozen=True, kw_only=True)
class PointsRequest:
    """One player in one fixture, for a fitted points model to predict."""

    player: Player
    fixture: Fixture
    # The gameweek being predicted from: `min(gameweeks)` of the window the model
    # was fitted for, not the fixture's own gameweek.
    root_gameweek: int
    season: str
    dbsession: Session


@dataclass(frozen=True)
class InvolvementShare:
    """One player's share of one of their team's goals, for a full match."""

    prob_score: float
    prob_assist: float


@dataclass(frozen=True)
class PointsPrediction:
    """
    What a points model expects a player to score in one fixture.

    Only `expected_points` is required, so a model does not need to have any notion
    of minutes, involvement or components.

    The other fields are optional details of how the prediction was made. Any that
    are filled in can be scored against what actually happened, and any left as
    None are skipped, without counting against the model.
    """

    expected_points: float
    expected_minutes: float | None = None
    # Rates rather than points, so they can be scored using the minutes actually
    # played instead of the predicted minutes.
    involvement: InvolvementShare | None = None
    # Expected points per component name, summing to `expected_points`.
    components: Mapping[str, float] | None = None


class PointsModel(Protocol):
    """
    Predicts how many points a player will score in a fixture.

    The default is `ComponentPointsModel`, which combines a team model, a player
    model, a minutes model and a list of components. Other points models do not
    need that structure, e.g. one could predict points directly by regression on
    any set of features.
    """

    def fit(self, request: PointsFitRequest) -> "PointsModel":
        """Fit to everything before the window, and return self."""
        ...

    def predict(self, request: PointsRequest) -> PointsPrediction:
        """What this player is expected to score in this fixture."""
        ...
