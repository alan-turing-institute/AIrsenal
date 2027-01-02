"""
Transfer optimizers: one module per way of searching a whole gameweek window.

`TRANSFER_OPTIMIZERS` maps a `--transfer-optimizer` name to a factory. Like
`TEAM_MODELS`, its factories are not zero-argument: each takes the search flags as
optional keyword-only arguments, and raises an error for any that it does not use.
"""

from collections.abc import Callable
from dataclasses import replace

from airsenal.core.lookup import ConfigError, lookup
from airsenal.optimization.protocols import TransferOptimizer
from airsenal.optimization.transfer_optimizers.auto import AutoOptimizer
from airsenal.optimization.transfer_optimizers.mcts import MCTSConfig, MCTSOptimizer
from airsenal.optimization.transfer_optimizers.tree_search import (
    TreeSearchConfig,
    TreeSearchOptimizer,
)

DEFAULT_TRANSFER_OPTIMIZER = "auto"


def _tree_search(
    *,
    n_threads: int | None = None,
    n_iterations: int | None = None,
    max_expansions: int | None = None,
    profile: bool = False,
) -> TreeSearchOptimizer:
    if max_expansions is not None:
        msg = "--max-expansions is the MCTS budget: the tree search makes every node"
        raise ConfigError(msg)
    config = TreeSearchConfig(profile=profile)
    if n_threads is not None:
        config = replace(config, n_threads=n_threads)
    if n_iterations is not None:
        config = replace(config, n_iterations=n_iterations)
    return TreeSearchOptimizer(config)


def _mcts(
    *,
    n_threads: int | None = None,
    n_iterations: int | None = None,
    max_expansions: int | None = None,
    profile: bool = False,
) -> MCTSOptimizer:
    if profile:
        msg = "--profile only profiles the tree search's workers"
        raise ConfigError(msg)
    config = MCTSConfig()
    if n_threads is not None:
        config = replace(config, n_threads=n_threads)
    if n_iterations is not None:
        config = replace(config, n_iterations=n_iterations)
    if max_expansions is not None:
        config = replace(config, max_expansions=max_expansions)
    return MCTSOptimizer(config)


def _auto(
    *,
    n_threads: int | None = None,
    n_iterations: int | None = None,
    max_expansions: int | None = None,
    profile: bool = False,
) -> AutoOptimizer:
    """Pass each flag to whichever of the two searches uses it."""
    return AutoOptimizer(
        tree_search=_tree_search(
            n_threads=n_threads, n_iterations=n_iterations, profile=profile
        ),
        mcts=_mcts(
            n_threads=n_threads,
            n_iterations=n_iterations,
            max_expansions=max_expansions,
        ),
    )


TRANSFER_OPTIMIZERS: dict[str, Callable[..., TransferOptimizer]] = {
    "auto": _auto,
    "mcts": _mcts,
    "tree_search": _tree_search,
}


def build_transfer_optimizer(
    name: str = DEFAULT_TRANSFER_OPTIMIZER,
    *,
    n_threads: int | None = None,
    n_iterations: int | None = None,
    max_expansions: int | None = None,
    profile: bool = False,
) -> TransferOptimizer:
    """The named transfer search, configured with the CLI flags for it."""
    return lookup(TRANSFER_OPTIMIZERS, name, "transfer optimizer")(
        n_threads=n_threads,
        n_iterations=n_iterations,
        max_expansions=max_expansions,
        profile=profile,
    )


__all__ = [
    "DEFAULT_TRANSFER_OPTIMIZER",
    "TRANSFER_OPTIMIZERS",
    "AutoOptimizer",
    "MCTSConfig",
    "MCTSOptimizer",
    "TreeSearchConfig",
    "TreeSearchOptimizer",
    "build_transfer_optimizer",
]
