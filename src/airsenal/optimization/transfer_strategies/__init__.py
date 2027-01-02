"""
Transfer strategies: one module per way of choosing a gameweek's transfers.

`StrategySet.name_for` decides which one to use for a move, both when running the
search and when setting the length of the progress bar.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from airsenal.core.lookup import lookup
from airsenal.optimization.moves import GameweekMove
from airsenal.optimization.protocols import TransferStrategy
from airsenal.optimization.transfer_strategies.double import DoubleTransferStrategy
from airsenal.optimization.transfer_strategies.full_squad import FullSquadStrategy
from airsenal.optimization.transfer_strategies.genetic import GeneticTransferStrategy
from airsenal.optimization.transfer_strategies.none import NoTransfersStrategy
from airsenal.optimization.transfer_strategies.random_search import (
    RandomTransferStrategy,
)
from airsenal.optimization.transfer_strategies.single import SingleTransferStrategy

TRANSFER_STRATEGIES: dict[str, Callable[[], TransferStrategy]] = {
    "double": DoubleTransferStrategy,
    "full_squad": FullSquadStrategy,
    "genetic": GeneticTransferStrategy,
    "none": NoTransfersStrategy,
    "random": RandomTransferStrategy,
    "single": SingleTransferStrategy,
}

# The strategy depends on the number of transfers: one or two are searched
# exhaustively, more with a genetic algorithm, and wildcards and free hits with a
# whole-squad optimizer.
_BY_TRANSFER_COUNT = {0: "none", 1: "single", 2: "double"}
_MANY_TRANSFERS = "genetic"
_REBUILD = "full_squad"


@dataclass(frozen=True)
class StrategySet:
    """
    Which strategy handles which move.

    Stores the names of strategies, rather than instances of them, so that it can be
    passed to the transfer search's worker processes, which create their own
    instances.
    """

    by_transfer_count: Mapping[int, str] = field(
        default_factory=lambda: dict(_BY_TRANSFER_COUNT)
    )
    many_transfers: str = _MANY_TRANSFERS
    rebuild: str = _REBUILD

    def name_for(self, move: GameweekMove) -> str:
        """The name of the strategy that handles this move."""
        if move.rebuilds_squad:
            return self.rebuild
        return self.by_transfer_count.get(move.n_transfers, self.many_transfers)

    def create(self, move: GameweekMove) -> TransferStrategy:
        """The strategy that handles this move."""
        return lookup(TRANSFER_STRATEGIES, self.name_for(move), "transfer strategy")()


DEFAULT_STRATEGIES = StrategySet()


__all__ = [
    "DEFAULT_STRATEGIES",
    "TRANSFER_STRATEGIES",
    "StrategySet",
    "TransferStrategy",
]
