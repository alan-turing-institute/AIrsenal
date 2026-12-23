"""
Monte Carlo tree search over a gameweek window's moves.

This searches the same tree as the exhaustive search, but only the most promising
parts of it. Each step uses UCB1 to select a node with a move not yet tried, makes that
move, and updates the estimated values of the nodes above it. Each node is only made
once, and `max_expansions` sets the maximum number of nodes to make.

There are no random rollouts. A node's value is the points from its plan so far, plus
the points its squad would score with no more transfers up to the end of the window.

Making the same move from the same node always gives the same squad and score, so the
score of each finished plan is exact. The result is therefore the plan with the best
score, not the most visited one.

With many gameweeks the search can reach `max_expansions` before any plan reaches the
last gameweek. The node with the best value is then used, with no transfers in the
remaining gameweeks, so the search always suggests moves for the first gameweeks.

Nearly all of the time is spent making nodes, so if `num_thread` is more than one they
are made by worker processes, while this process keeps the tree. Moves that a worker is
still making count as visits in UCB1, so that workers explore different parts of the
tree.
"""

import math
import multiprocessing
import os
import random
from collections.abc import Callable
from concurrent.futures import (
    FIRST_COMPLETED,
    Executor,
    Future,
    ProcessPoolExecutor,
    wait,
)
from dataclasses import dataclass, field

from airsenal.core.console import progress_bar
from airsenal.core.logging import get_logger, relay_child_logs
from airsenal.optimization.moves import GameweekMove, calc_free_transfers
from airsenal.optimization.plan import (
    GameweekOutcome,
    Plan,
    TransferSearchResult,
    baseline_plan,
)
from airsenal.optimization.protocols import (
    DEFAULT_NUM_ITERATIONS,
    Proposal,
    TransferRequest,
    TransferSearchRequest,
)
from airsenal.optimization.squad_score import (
    get_discount_factor,
    get_discounted_squad_score,
)
from airsenal.optimization.transfer_optimizers.branches import (
    make_best_transfers,
    next_gameweek_transfers,
)
from airsenal.optimization.transfer_strategies import DEFAULT_STRATEGIES, StrategySet
from airsenal.squad.player import CandidateCache
from airsenal.squad.squad import Squad

logger = get_logger(__name__)

# (move, free transfers it leaves, total hit including it, hit this gameweek), as
# `next_gameweek_transfers` returns them.
type Branch = tuple[GameweekMove, int, int, int]

# What making a move returns, as `make_best_transfers` does.
type MadeNode = tuple[Squad, Proposal, float]


@dataclass(frozen=True)
class MCTSConfig:
    """Settings for the Monte Carlo search."""

    # Maximum number of nodes to make. The full tree has about 1,000 nodes for six
    # gameweeks and 2,700 for seven, where the best plan was found within 310.
    max_expansions: int = 300
    # How much to favour moves that have rarely been tried over those with the best
    # value so far. In units of points, like the values of nodes.
    exploration_constant: float = 5.0
    num_iterations: int = DEFAULT_NUM_ITERATIONS
    # Number of worker processes. If one, everything runs in this process, which is
    # the only way to get repeatable results with a seed.
    num_thread: int = 4
    seed: int | None = None
    strategies: StrategySet = field(default_factory=lambda: DEFAULT_STRATEGIES)


def _make_node(
    request: TransferSearchRequest,
    config: MCTSConfig,
    squad: Squad,
    move: GameweekMove,
    depth: int,
    candidates: CandidateCache,
) -> MadeNode:
    """Make one move from a node's squad, in the same way as the exhaustive search."""
    transfer_request = TransferRequest(
        move=move,
        squad=squad,
        tag=request.tag,
        gameweeks=request.gameweeks[depth:],
        root_gameweek=request.gameweeks[0],
        season=request.season,
        num_iterations=config.num_iterations,
        scoring=request.scoring,
        squad_optimizer=request.squad_optimizer,
        candidates=candidates,
    )
    return make_best_transfers(transfer_request, config.strategies.create(move))


def _candidates_for(request: TransferSearchRequest) -> CandidateCache:
    """Candidate players for every node of `request`, with prices at its root."""
    return CandidateCache(request.gameweeks[0], request.season)


# The search a worker process is making nodes for, and the candidate players it has
# created so far. Set when the worker starts, so it is not sent with every node.
_worker_search: tuple[TransferSearchRequest, MCTSConfig, CandidateCache] | None = None


def _start_worker(request: TransferSearchRequest, config: MCTSConfig) -> None:
    global _worker_search  # noqa: PLW0603
    _worker_search = (request, config, _candidates_for(request))


def _make_node_in_worker(squad: Squad, move: GameweekMove, depth: int) -> MadeNode:
    if _worker_search is None:
        msg = "An MCTS worker was asked for a node before it was started"
        raise RuntimeError(msg)
    request, config, candidates = _worker_search
    return _make_node(request, config, squad, move, depth, candidates)


def _executor(request: TransferSearchRequest, config: MCTSConfig) -> Executor:
    """
    The worker pool that makes nodes.

    Workers are forked, like in the tree search, so the request and config don't need
    to be pickled, and workers don't start jax again.
    """
    context = multiprocessing.get_context("fork") if os.name == "posix" else None
    return ProcessPoolExecutor(
        max_workers=config.num_thread,
        mp_context=context,
        initializer=_start_worker,
        initargs=(request, config),
    )


class _Node:
    """One node of the search tree: a partial plan and the resulting squad."""

    def __init__(
        self,
        squad: Squad,
        plan: Plan,
        free_transfers: int,
        hit_so_far: int,
        parent: "_Node | None" = None,
    ) -> None:
        self.squad = squad
        self.plan = plan
        self.free_transfers = free_transfers
        self.hit_so_far = hit_so_far
        self.parent = parent
        self.children: list[_Node] = []
        # None until the node is first reached, then the moves not yet made
        self.untried: list[Branch] | None = None
        self.visits = 0
        self.total_value = 0.0
        # points so far plus the squad's points if unchanged, once the node is made
        self.value: float | None = None
        # number of moves workers are still making at or below this node
        self.pending = 0
        # every node below this one has been made
        self.exhausted = False

    @property
    def depth(self) -> int:
        return len(self.plan)

    @property
    def mean_value(self) -> float:
        return self.total_value / self.visits


class _Search:
    """One run of the search, holding the tree and the plans it finished."""

    def __init__(self, request: TransferSearchRequest, config: MCTSConfig) -> None:
        self.request = request
        self.config = config
        self.rng = random.Random(config.seed)
        self.n_gameweeks = len(request.gameweeks)
        self.finished: list[Plan] = []
        self.candidates = _candidates_for(request)
        # number of moves started, and number of moves completed
        self.claimed = 0
        self.expansions = 0
        self.root = _Node(
            request.starting_squad,
            Plan(root_gameweek=request.gameweeks[0]),
            request.num_free_transfers,
            0,
        )

    def branches(self, node: _Node) -> list[Branch]:
        constraints = self.request.constraints
        gameweek = self.request.gameweeks[node.depth]
        return next_gameweek_transfers(
            node.free_transfers,
            node.hit_so_far,
            self.request.chips_used_up(node.plan, gameweek),
            max_total_hit=constraints.max_total_hit,
            allow_unused_transfers=constraints.allow_unused_transfers,
            max_opt_transfers=constraints.max_opt_transfers,
            chips=self.request.chip_schedule.for_gameweek(gameweek),
            max_free_transfers=constraints.max_free_transfers,
        )

    def attach(self, node: _Node, branch: Branch, made: MadeNode) -> _Node:
        """Add the node that making `branch` from `node` produced."""
        move, free_transfers, hit_so_far, hit_this_gameweek = branch
        new_squad, proposal, points = made
        self.expansions += 1
        gameweek = self.request.gameweeks[node.depth]
        discount_factor = get_discount_factor(node.plan.root_gameweek, gameweek)
        plan = node.plan.extend(
            GameweekOutcome(
                gameweek=gameweek,
                move=move,
                points=points - hit_this_gameweek * discount_factor,
                discount_factor=discount_factor,
                points_hit=hit_this_gameweek,
                free_transfers=free_transfers,
                players_in=tuple(proposal.players_in),
                players_out=tuple(proposal.players_out),
                bank=new_squad.budget,
            )
        )
        child = _Node(new_squad, plan, free_transfers, hit_so_far, parent=node)
        node.children.append(child)
        if child.depth == self.n_gameweeks:
            self.finished.append(plan)
        return child

    def value(self, node: _Node) -> float:
        """Points so far, plus the squad's score if unchanged until the end."""
        remaining = self.request.gameweeks[node.depth :]
        if not remaining:
            return node.plan.total_score
        return node.plan.total_score + get_discounted_squad_score(
            node.squad,
            remaining,
            self.request.tag,
            root_gameweek=node.plan.root_gameweek,
            sub_weights=self.request.scoring.sub_weights,
        )

    def claimable(self, node: _Node) -> bool:
        """Whether there is a move left to start at or below `node`."""
        if node.exhausted or node.depth == self.n_gameweeks:
            return False
        if node.untried is None or node.untried:
            return True
        return any(self.claimable(child) for child in node.children)

    def select(self) -> _Node:
        """Descend by UCB1 to the first node that still has a move to make."""
        node = self.root
        while node.untried == [] and node.depth < self.n_gameweeks:
            parent = node
            candidates = [child for child in node.children if self.claimable(child)]
            node = max(candidates, key=lambda child: self.ucb(child, parent))
        return node

    def ucb(self, child: _Node, parent: _Node) -> float:
        # pending moves count as visits, so other parts of the tree are tried next
        exploration = math.sqrt(
            math.log(parent.visits + parent.pending) / (child.visits + child.pending)
        )
        return child.mean_value + self.config.exploration_constant * exploration

    def mark_exhausted(self, node: _Node | None) -> None:
        """Mark `node` as exhausted, and any ancestors with no other moves left."""
        while node is not None:
            if node.depth < self.n_gameweeks and not (
                node.untried == []
                and node.pending == 0
                and all(child.exhausted for child in node.children)
            ):
                return
            node.exhausted = True
            node = node.parent

    def back_up(self, node: _Node, value: float) -> None:
        node.value = value
        current: _Node | None = node
        while current is not None:
            current.visits += 1
            current.total_value += value
            current = current.parent

    def mark_pending(self, node: _Node, change: int) -> None:
        current: _Node | None = node
        while current is not None:
            current.pending += change
            current = current.parent

    def claim(self) -> tuple[_Node, Branch] | None:
        """
        Choose the next move to make and mark it as pending, or None if none are left.

        Any nodes found to have no legal moves are marked as exhausted.
        """
        while self.claimed < self.config.max_expansions and self.claimable(self.root):
            node = self.select()
            if node.untried is None:
                node.untried = self.branches(node)
            if node.untried:
                branch = node.untried.pop(self.rng.randrange(len(node.untried)))
                self.claimed += 1
                self.mark_pending(node, 1)
                return node, branch
            self.mark_exhausted(node)
            self.back_up(node, self.value(node))
        return None

    def complete(self, node: _Node, branch: Branch, made: MadeNode) -> None:
        """Add a completed move to the tree, and update the nodes above it."""
        self.mark_pending(node, -1)
        child = self.attach(node, branch, made)
        self.mark_exhausted(child)
        self.back_up(child, self.value(child))

    def run(self, executor: Executor | None = None) -> TransferSearchResult:
        """Run the search, in this process or using `executor`'s workers if given."""
        with progress_bar(transient=True) as progress:
            task = progress.add_task("Nodes searched", total=self.config.max_expansions)
            if executor is None:
                while (claim := self.claim()) is not None:
                    node, branch = claim
                    made = _make_node(
                        self.request,
                        self.config,
                        node.squad,
                        branch[0],
                        node.depth,
                        self.candidates,
                    )
                    self.complete(node, branch, made)
                    progress.advance(task)
            else:
                self.run_in(executor, lambda: progress.advance(task))

        plans = list(self.finished)
        unfinished = self.best_unfinished()
        if unfinished is not None and (
            not plans or unfinished[1] > max(p.total_score for p in plans)
        ):
            node = unfinished[0]
            if not plans:
                logger.warning(
                    "MCTS finished no plan within %s nodes: the best partial plan "
                    "covers %s of %s gameweeks and holds its squad from there",
                    self.config.max_expansions,
                    node.depth,
                    self.n_gameweeks,
                )
            plans.append(self.held_plan(node))
        if not any(plan.is_baseline for plan in plans):
            # always include the baseline, which the search may not have reached, to
            # compare to and to use if no nodes were made
            plans.append(
                baseline_plan(
                    self.request.starting_squad,
                    self.request.gameweeks,
                    self.request.tag,
                    sub_weights=self.request.scoring.sub_weights,
                )
            )
        return TransferSearchResult.from_plans(plans)

    def best_unfinished(self) -> tuple[_Node, float] | None:
        """The best node before the last gameweek, and its value."""
        candidates: list[tuple[_Node, float]] = []
        stack = list(self.root.children)
        while stack:
            node = stack.pop()
            stack.extend(node.children)
            if node.depth < self.n_gameweeks and node.value is not None:
                candidates.append((node, node.value))
        return max(candidates, key=lambda candidate: candidate[1], default=None)

    def held_plan(self, node: _Node) -> Plan:
        """`node`'s plan, with no transfers in the remaining gameweeks."""
        plan = node.plan
        free_transfers = node.free_transfers
        for gameweek in self.request.gameweeks[node.depth :]:
            discount_factor = get_discount_factor(plan.root_gameweek, gameweek)
            free_transfers = calc_free_transfers(
                GameweekMove(),
                free_transfers,
                self.request.constraints.max_free_transfers,
            )
            plan = plan.extend(
                GameweekOutcome(
                    gameweek=gameweek,
                    move=GameweekMove(),
                    points=get_discounted_squad_score(
                        node.squad,
                        [gameweek],
                        self.request.tag,
                        root_gameweek=plan.root_gameweek,
                        sub_weights=self.request.scoring.sub_weights,
                    ),
                    discount_factor=discount_factor,
                    points_hit=0,
                    free_transfers=free_transfers,
                    bank=node.squad.budget,
                )
            )
        return plan

    def run_in(self, executor: Executor, advance: Callable[[], None]) -> None:
        """Make up to `num_thread` moves at a time, until there are none left."""
        out: dict[Future[MadeNode], tuple[_Node, Branch]] = {}
        while True:
            while len(out) < self.config.num_thread:
                claim = self.claim()
                if claim is None:
                    break
                node, branch = claim
                future = executor.submit(
                    _make_node_in_worker, node.squad, branch[0], node.depth
                )
                out[future] = claim
            if not out:
                return
            done, _ = wait(out, return_when=FIRST_COMPLETED)
            for future in done:
                node, branch = out.pop(future)
                self.complete(node, branch, future.result())
                advance()


class MCTSOptimizer:
    """Chooses transfers by searching the most promising parts of the plan tree."""

    def __init__(self, config: MCTSConfig | None = None) -> None:
        self.config = config if config is not None else MCTSConfig()

    def search(self, request: TransferSearchRequest) -> TransferSearchResult:
        search = _Search(request, self.config)
        if self.config.num_thread <= 1:
            return search.run()
        # Workers are forked inside this block, so their logs are relayed through this
        # process and don't interfere with the progress bar.
        with relay_child_logs(), _executor(request, self.config) as executor:
            return search.run(executor)
