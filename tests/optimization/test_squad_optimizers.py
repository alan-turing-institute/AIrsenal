"""
Tests for the squad optimizers, and choosing which one to use.

They are used for building a new squad and for wildcards and free hits. It should be
possible to use a different optimizer without changing the code for either.
"""

from dataclasses import replace
from types import SimpleNamespace

from airsenal.game.enums import Chip
from airsenal.optimization.moves import GameweekMove
from airsenal.optimization.protocols import SquadRequest, TransferRequest
from airsenal.optimization.squad_optimizers import (
    GeneticAlgorithmConfig,
    GeneticSquadOptimizer,
)
from airsenal.optimization.squad_score import SquadScoringConfig
from airsenal.optimization.strategies import TRANSFER_STRATEGIES
from airsenal.optimization.strategies.full_squad import FullSquadStrategy
from airsenal.squad.squad import SubWeights


class StubSquad:
    """The parts of a Squad needed for wildcards and free hits."""

    def __init__(self, player_ids=()):
        self.players = [SimpleNamespace(player_id=i) for i in player_ids]
        self.valued_at = []

    def sale_value(self, gameweek, use_api=False):  # noqa: ARG002
        self.valued_at.append(gameweek)
        return 1000

    def sort(self):
        pass


class StubSquadOptimizer:
    """A fake optimizer that records its requests and returns a fixed squad."""

    def __init__(self, squad=None, increments=7):
        self.squad = squad if squad is not None else StubSquad()
        self.increments = increments
        self.requests = []

    def num_increments(self, effort=None):
        return self.increments if effort is None else effort + self.increments

    def optimize(self, request):
        self.requests.append(request)
        return self.squad


def test_genetic_algorithm_defaults():
    config = GeneticAlgorithmConfig()
    assert config.population_size == 100
    assert config.generations == 100
    assert config.crossover_prob == 0.7
    assert config.mutation_prob == 0.3
    assert config.tournament_size == 3
    assert config.random_state is None


def test_scaled_sets_population_and_generations():
    """The transfer search only has one setting, which is used for both."""
    scaled = GeneticAlgorithmConfig().scaled(7)
    assert scaled.population_size == 7
    assert scaled.generations == 7


def test_scaled_keeps_other_settings():
    base = GeneticAlgorithmConfig(tournament_size=5, random_state=1)
    assert base.scaled(9) == replace(base, population_size=9, generations=9)


def test_num_increments_is_number_of_generations():
    config = GeneticAlgorithmConfig(generations=30)
    assert GeneticSquadOptimizer(config).num_increments() == 30


def test_effort_changes_search_but_not_optimizer():
    """
    The size of the search can be set with the request's `effort`.

    Wildcards and free hits use --num-iterations for this. It isn't set when building a
    new squad, so the optimizer's own config is used.
    """
    optimizer = GeneticSquadOptimizer()

    assert optimizer.num_increments(20) == 20
    assert optimizer.num_increments() == 100
    # the optimizer's own config hasn't changed
    assert optimizer.config.generations == 100
    assert optimizer.config.population_size == 100


def test_effort_keeps_other_settings():
    optimizer = GeneticSquadOptimizer(
        GeneticAlgorithmConfig(tournament_size=5, random_state=1)
    )
    sized = optimizer._config_for(20)

    assert sized.population_size == 20
    assert sized.generations == 20
    assert sized.tournament_size == 5
    assert sized.random_state == 1


def test_request_default_scoring():
    """The usual budget and bench weights are used if no scoring is given."""
    request = SquadRequest(gameweeks=[1], tag="t", season="2526")

    assert request.scoring.budget == 1000
    assert request.scoring.dummy_sub_cost == 45
    assert request.scoring.sub_weights == SubWeights(
        GKP=0.03, outfield=(0.65, 0.3, 0.1)
    )


def test_progress_callback_is_optional():
    # SquadOpt.optimize only reports progress if it is given a function to do it
    SquadRequest(gameweeks=[1], tag="t", season="2526").advance_progress(1.0)

    seen = []
    watched = SquadRequest(gameweeks=[1], tag="t", season="2526", progress=seen.append)
    watched.advance_progress(3.5)
    assert seen == [3.5]


def _rebuild_request(squad_optimizer=None, num_iterations=100):
    return TransferRequest(
        move=GameweekMove(chip=Chip.WILDCARD),
        squad=StubSquad([1, 2, 3]),  # ty: ignore[invalid-argument-type]
        tag="t",
        gameweeks=[1, 2],
        root_gameweek=1,
        season="2526",
        num_iterations=num_iterations,
        squad_optimizer=squad_optimizer,
    )


def test_full_squad_uses_genetic_algorithm_by_default():
    """The genetic algorithm is used if the request has no optimizer."""
    strategy = TRANSFER_STRATEGIES["full_squad"]()
    assert isinstance(strategy._optimizer(_rebuild_request()), GeneticSquadOptimizer)


def test_full_squad_uses_num_iterations():
    """
    Wildcards and free hits use the transfer search's number of iterations.

    This sets the size of the search for the new squad.
    """
    strategy = TRANSFER_STRATEGIES["full_squad"]()
    assert strategy.num_increments(_rebuild_request(num_iterations=9)) == 9


def test_full_squad_num_increments_from_request_optimizer():
    """The number of steps is from the optimizer, for the effort in the request."""
    strategy = FullSquadStrategy()
    stub = StubSquadOptimizer(increments=42)

    assert strategy.num_increments(_rebuild_request(stub, num_iterations=15)) == 57


def test_full_squad_uses_optimizer_from_request():
    """
    Strategies get their settings from the request.

    `TRANSFER_STRATEGIES` creates strategies without any arguments, so they can't be
    given any other way.
    """
    stub = StubSquadOptimizer(squad=StubSquad([1, 4, 5]))
    request = _rebuild_request(stub)

    proposal = FullSquadStrategy().propose(request)

    assert proposal.squad is stub.squad
    # player 1 is in both squads, so is not transferred in or out
    assert proposal.players_in == [4, 5]
    assert proposal.players_out == [2, 3]
    assert len(stub.requests) == 1
    assert stub.requests[0].effort == request.num_iterations


def test_request_budget_is_from_scoring_config():
    scoring = SquadScoringConfig(budget=825)
    request = SquadRequest(gameweeks=[1], tag="t", season="2526", scoring=scoring)
    assert request.scoring.budget == 825


def test_full_squad_uses_prices_from_root_gameweek():
    """
    A wildcard later in a plan uses prices from the plan's root gameweek.

    Its budget is the `Squad.sale_value` in the root gameweek, so the new players'
    prices must be from the same gameweek. Later prices are not known yet.
    """
    stub = StubSquadOptimizer(squad=StubSquad([1, 2, 3]))
    request = replace(_rebuild_request(stub), gameweeks=[3, 4], root_gameweek=1)

    FullSquadStrategy().propose(request)

    assert request.squad.valued_at == [1]
    assert stub.requests[0].root_gameweek == 1
    # it is still scored on the remaining gameweeks in the plan
    assert stub.requests[0].gameweeks == [3, 4]
