"""
Uses the exhaustive tree search for small trees, and Monte Carlo search for big ones.

The time taken depends on the number of nodes (partial plans) evaluated. The
exhaustive search evaluates all of them and always finds the best plan, but the Monte
Carlo search stops at a maximum number. This makes it much faster for big trees, and
for six and seven gameweeks it found the same best plan as the exhaustive search well
within its default limit.
"""

from airsenal.core.logging import get_logger
from airsenal.optimization.plan import TransferSearchResult
from airsenal.optimization.protocols import TransferSearchRequest
from airsenal.optimization.transfer_optimizers.branches import count_tree_nodes
from airsenal.optimization.transfer_optimizers.mcts import MCTSOptimizer
from airsenal.optimization.transfer_optimizers.tree_search import TreeSearchOptimizer

logger = get_logger(__name__)

# Use the Monte Carlo search if the tree has more than this many times its maximum
# number of nodes. For smaller trees it would evaluate most of the nodes anyway, but
# without being certain of finding the best plan.
TREE_TO_BUDGET_RATIO = 2


class AutoOptimizer:
    """Chooses the tree search or the Monte Carlo search by the size of the tree."""

    def __init__(
        self,
        tree_search: TreeSearchOptimizer | None = None,
        mcts: MCTSOptimizer | None = None,
    ) -> None:
        self.tree_search = (
            tree_search if tree_search is not None else TreeSearchOptimizer()
        )
        self.mcts = mcts if mcts is not None else MCTSOptimizer()

    def search(self, request: TransferSearchRequest) -> TransferSearchResult:
        n_nodes = count_tree_nodes(
            request, every_transfer_count=self.tree_search.config.every_transfer_count
        )
        budget = self.mcts.config.max_expansions
        if n_nodes > TREE_TO_BUDGET_RATIO * budget:
            logger.info(
                "The plan tree has %s nodes: searching at most %s of them by MCTS",
                n_nodes,
                budget,
            )
            return self.mcts.search(request)
        logger.info("The plan tree has %s nodes: searching all of them", n_nodes)
        return self.tree_search.search(request)
