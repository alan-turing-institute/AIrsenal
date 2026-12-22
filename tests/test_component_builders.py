"""Tests for creating components with `build_<kind>(name, **overrides)`."""

import pytest

from airsenal.core.lookup import ConfigError
from airsenal.optimization.squad_optimizers import (
    DEFAULT_SQUAD_OPTIMIZER,
    GeneticAlgorithmConfig,
    build_squad_optimizer,
)
from airsenal.optimization.transfer_optimizers import (
    AutoOptimizer,
    MCTSConfig,
    TreeSearchConfig,
    build_transfer_optimizer,
)
from airsenal.prediction.player_models import build_player_model
from airsenal.prediction.team_models import build_team_model

BUILDERS = {
    "player model": build_player_model,
    "team model": build_team_model,
    "squad optimizer": build_squad_optimizer,
    "transfer optimizer": build_transfer_optimizer,
}


@pytest.mark.parametrize("kind", BUILDERS)
def test_default_components(kind):
    """The default component is created if no name is given."""
    assert BUILDERS[kind]() is not None


@pytest.mark.parametrize("kind", BUILDERS)
def test_unknown_name_lists_valid_names(kind):
    with pytest.raises(ConfigError) as excinfo:
        BUILDERS[kind]("nope")
    assert "nope" in str(excinfo.value)
    assert "Choose from" in str(excinfo.value)


def test_tree_search_options():
    optimizer = build_transfer_optimizer(
        "tree_search", num_thread=3, num_iterations=7, profile=True
    )
    assert optimizer.config.num_thread == 3
    assert optimizer.config.num_iterations == 7
    assert optimizer.config.profile is True


def test_tree_search_default_options():
    optimizer = build_transfer_optimizer("tree_search", num_thread=3)
    assert optimizer.config.num_iterations == TreeSearchConfig().num_iterations


def test_mcts_options():
    optimizer = build_transfer_optimizer(
        "mcts", num_thread=3, num_iterations=7, max_expansions=11
    )
    assert optimizer.config.num_thread == 3
    assert optimizer.config.num_iterations == 7
    assert optimizer.config.max_expansions == 11


def test_mcts_default_options():
    optimizer = build_transfer_optimizer("mcts", num_thread=3)
    assert optimizer.config.max_expansions == MCTSConfig().max_expansions


def test_default_transfer_optimizer_is_auto():
    assert isinstance(build_transfer_optimizer(), AutoOptimizer)


def test_auto_optimizer_options():
    optimizer = build_transfer_optimizer(
        "auto", num_thread=3, num_iterations=7, max_expansions=11, profile=True
    )
    assert isinstance(optimizer, AutoOptimizer)
    for config in (optimizer.tree_search.config, optimizer.mcts.config):
        assert config.num_thread == 3
        assert config.num_iterations == 7
    assert optimizer.mcts.config.max_expansions == 11
    assert optimizer.tree_search.config.profile is True


@pytest.mark.parametrize(
    ("name", "flag"),
    [("tree_search", {"max_expansions": 11}), ("mcts", {"profile": True})],
    ids=["a budget for the tree search", "profiling the mcts"],
)
def test_unused_transfer_optimizer_option_raises(name, flag):
    with pytest.raises(ConfigError):
        build_transfer_optimizer(name, **flag)


def test_genetic_algorithm_options():
    optimizer = build_squad_optimizer(
        DEFAULT_SQUAD_OPTIMIZER, num_generations=11, population_size=13
    )
    assert optimizer.config.generations == 11
    assert optimizer.config.population_size == 13


def test_genetic_algorithm_default_options():
    optimizer = build_squad_optimizer(DEFAULT_SQUAD_OPTIMIZER, num_generations=11)
    assert optimizer.config.population_size == GeneticAlgorithmConfig().population_size
