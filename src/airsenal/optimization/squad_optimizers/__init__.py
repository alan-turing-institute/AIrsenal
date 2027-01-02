"""
Whole-squad optimizers: one module per way of picking fifteen players.

`SQUAD_OPTIMIZERS` maps a `--squad-optimizer` name to a factory, which is called with
the CLI flags for squad optimizers. A factory raises an error for a flag its optimizer
doesn't use.
"""

from collections.abc import Callable
from dataclasses import replace

from airsenal.core.lookup import ConfigError, lookup
from airsenal.optimization.protocols import SquadOptimizer
from airsenal.optimization.squad_optimizers.genetic import (
    GeneticAlgorithmConfig,
    GeneticSquadOptimizer,
)
from airsenal.optimization.squad_optimizers.milp import MILPConfig, MILPSquadOptimizer

DEFAULT_SQUAD_OPTIMIZER = "milp"


def _genetic(
    *, n_generations: int | None = None, population_size: int | None = None
) -> GeneticSquadOptimizer:
    config = GeneticAlgorithmConfig()
    if n_generations is not None:
        config = replace(config, n_generations=n_generations)
    if population_size is not None:
        config = replace(config, population_size=population_size)
    return GeneticSquadOptimizer(config)


def _milp(
    *, n_generations: int | None = None, population_size: int | None = None
) -> MILPSquadOptimizer:
    if n_generations is not None or population_size is not None:
        msg = (
            "--n-generations and --population-size only apply to the genetic "
            "algorithm: add --squad-optimizer genetic to use it"
        )
        raise ConfigError(msg)
    return MILPSquadOptimizer()


SQUAD_OPTIMIZERS: dict[str, Callable[..., SquadOptimizer]] = {
    "genetic": _genetic,
    "milp": _milp,
}


def build_squad_optimizer(
    name: str = DEFAULT_SQUAD_OPTIMIZER,
    *,
    n_generations: int | None = None,
    population_size: int | None = None,
) -> SquadOptimizer:
    """The named whole-squad optimizer, configured with the CLI flags for it."""
    return lookup(SQUAD_OPTIMIZERS, name, "squad optimizer")(
        n_generations=n_generations, population_size=population_size
    )


__all__ = [
    "DEFAULT_SQUAD_OPTIMIZER",
    "SQUAD_OPTIMIZERS",
    "GeneticAlgorithmConfig",
    "GeneticSquadOptimizer",
    "MILPConfig",
    "MILPSquadOptimizer",
    "build_squad_optimizer",
]
