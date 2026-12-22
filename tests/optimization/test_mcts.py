"""
Tests for the Monte Carlo tree search for transfers, with made-up scores.

The score of each move only depends on the move and the gameweek, so the best plan can
also be found by checking them all. The workers are threads rather than processes, as
forking isn't safe with pytest on macOS.
"""

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from airsenal.game.enums import Chip
from airsenal.optimization.moves import ChipGameweeks, ChipSchedule, GameweekMove
from airsenal.optimization.plan import GameweekOutcome, Plan
from airsenal.optimization.protocols import (
    Proposal,
    TransferConstraints,
    TransferRequest,
    TransferSearchRequest,
)
from airsenal.optimization.transfer_optimizers import (
    TRANSFER_OPTIMIZERS,
    build_transfer_optimizer,
    mcts,
)
from airsenal.optimization.transfer_optimizers.branches import (
    count_tree_nodes,
    next_gameweek_transfers,
)
from airsenal.optimization.transfer_optimizers.mcts import MCTSConfig, MCTSOptimizer

GAMEWEEKS = [5, 6, 7]


def _points(move: GameweekMove, gameweek: int) -> float:
    """A made-up score, where the best plan has different moves each gameweek."""
    if move.chip is Chip.WILDCARD:
        return 9.0 if gameweek == 6 else 1.0
    return float((move.n_transfers * gameweek) % 5) + 0.5 * move.n_transfers


class _Squad:
    budget = 0


@pytest.fixture(autouse=True)
def made_up_scores(monkeypatch):
    """Score every move with `_points`, and the baseline plan as zero."""
    calls = []

    def make_best_transfers(request: TransferRequest, strategy):
        calls.append(request.move)
        squad = request.squad
        points = _points(request.move, request.transfer_gameweek)
        return squad, Proposal(squad, [], []), points

    def baseline_plan(squad, gameweeks, tag, root_gameweek=None, *, sub_weights):
        outcomes = tuple(
            GameweekOutcome(
                gameweek=gameweek,
                move=GameweekMove(),
                points=_points(GameweekMove(), gameweek),
                discount_factor=1.0,
                points_hit=0,
                free_transfers=0,
            )
            for gameweek in gameweeks
        )
        return Plan(root_gameweek=gameweeks[0], outcomes=outcomes)

    monkeypatch.setattr(mcts, "make_best_transfers", make_best_transfers)
    monkeypatch.setattr(mcts, "get_discounted_squad_score", lambda *a, **k: 0.0)
    monkeypatch.setattr(mcts, "get_discount_factor", lambda *a, **k: 1.0)
    monkeypatch.setattr(mcts, "baseline_plan", baseline_plan)
    return calls


@pytest.fixture(autouse=True)
def thread_workers(monkeypatch):
    """Use threads for the workers instead of forked processes."""

    def executor(request, config):
        return ThreadPoolExecutor(
            max_workers=config.num_thread,
            initializer=mcts._start_worker,
            initargs=(request, config),
        )

    monkeypatch.setattr(mcts, "_executor", executor)


def _request(
    constraints: TransferConstraints | None = None,
    chips: ChipGameweeks | None = None,
    num_free_transfers: int = 1,
    gameweeks: list[int] = GAMEWEEKS,
) -> TransferSearchRequest:
    return TransferSearchRequest(
        starting_squad=_Squad(),  # ty: ignore[invalid-argument-type]
        gameweeks=gameweeks,
        tag="tag",
        season="2425",
        chip_schedule=ChipSchedule.from_gameweeks(gameweeks, chips or ChipGameweeks()),
        num_free_transfers=num_free_transfers,
        constraints=constraints or TransferConstraints(),
    )


def _brute_force(request: TransferSearchRequest) -> tuple[float, int]:
    """The best total score in the whole tree, and how many nodes the tree has."""
    constraints = request.constraints

    def walk(depth, free_transfers, hit_so_far, chips_played):
        if depth == len(request.gameweeks):
            return 0.0, 0
        gameweek = request.gameweeks[depth]
        branches = next_gameweek_transfers(
            free_transfers,
            hit_so_far,
            chips_played,
            max_total_hit=constraints.max_total_hit,
            allow_unused_transfers=constraints.allow_unused_transfers,
            max_opt_transfers=constraints.max_opt_transfers,
            chips=request.chip_schedule.for_gameweek(gameweek),
            max_free_transfers=constraints.max_free_transfers,
        )
        best, nodes = float("-inf"), 0
        for move, new_free_transfers, new_hit, hit in branches:
            rest, rest_nodes = walk(
                depth + 1, new_free_transfers, new_hit, [*chips_played, move.chip]
            )
            best = max(best, _points(move, gameweek) - hit + rest)
            nodes += 1 + rest_nodes
        return best, nodes

    return walk(0, request.num_free_transfers, 0, [])


@pytest.mark.parametrize(
    "request_",
    [
        _request(),
        _request(TransferConstraints(max_total_hit=None, max_opt_transfers=3)),
        _request(chips=ChipGameweeks(wildcard=0)),
    ],
    ids=["defaults", "no hit limit", "wildcard any gameweek"],
)
@pytest.mark.parametrize("num_thread", [1, 4])
def test_finds_best_plan_if_budget_covers_tree(request_, num_thread):
    """If every node is searched, it must find the best plan."""
    best, n_nodes = _brute_force(request_)
    optimizer = MCTSOptimizer(
        MCTSConfig(max_expansions=10 * n_nodes, num_thread=num_thread, seed=0)
    )

    result = optimizer.search(request_)

    assert result.best.total_score == pytest.approx(best)
    assert len(result.best) == len(GAMEWEEKS)


@pytest.mark.parametrize(
    "request_",
    [
        _request(),
        _request(TransferConstraints(max_total_hit=None, max_opt_transfers=3)),
        _request(chips=ChipGameweeks(wildcard=0)),
    ],
    ids=["defaults", "no hit limit", "wildcard any gameweek"],
)
def test_tree_size_matches_number_of_nodes(request_):
    """The automatic optimizer compares this with the MCTS budget."""
    _, n_nodes = _brute_force(request_)

    assert count_tree_nodes(request_, every_transfer_count=True) == n_nodes


@pytest.mark.parametrize(
    ("constraints", "most"),
    [(TransferConstraints(), 2), (TransferConstraints(each_chip_once=True), 1)],
    ids=["default", "each_chip_once"],
)
def test_max_times_a_chip_is_played_in_a_plan(made_up_scores, constraints, most):
    """There is one gameweek from each half, so by default both can be wildcards."""
    request = _request(constraints, chips=ChipGameweeks(wildcard=0), gameweeks=[19, 20])
    n_nodes = count_tree_nodes(request, every_transfer_count=True)

    result = MCTSOptimizer(
        MCTSConfig(max_expansions=10 * n_nodes, num_thread=1, seed=0)
    ).search(request)

    played = [plan.chips_played.count(Chip.WILDCARD) for plan in result.considered]
    assert max(played) == most
    assert len(made_up_scores) == n_nodes


def test_each_chip_once_ignores_chips_already_played():
    request = replace(
        _request(TransferConstraints(each_chip_once=True), gameweeks=[20, 21]),
        chips_played=((18, Chip.WILDCARD),),
    )

    assert request.chips_used_up(Plan(root_gameweek=20), 20) == ()


@pytest.mark.parametrize("num_thread", [1, 4])
def test_search_stops_after_every_node(made_up_scores, num_thread):
    """
    Using the rest of the budget would only repeat plans already searched.

    A node isn't complete until the workers have finished all the moves below it.
    """
    request = _request(TransferConstraints(max_total_hit=None, max_opt_transfers=3))
    _, n_nodes = _brute_force(request)

    MCTSOptimizer(
        MCTSConfig(max_expansions=10 * n_nodes, num_thread=num_thread, seed=0)
    ).search(request)

    assert len(made_up_scores) == n_nodes


def test_nodes_are_not_repeated(made_up_scores):
    request = _request(TransferConstraints(max_total_hit=None, max_opt_transfers=3))

    result = MCTSOptimizer(MCTSConfig(max_expansions=1000, seed=0)).search(request)

    labels = [plan.label() for plan in result.considered]
    assert len(labels) == len(set(labels))


@pytest.mark.parametrize("num_thread", [1, 4])
@pytest.mark.parametrize("max_expansions", [1, 5, 12])
def test_budget_is_number_of_nodes(made_up_scores, max_expansions, num_thread):
    MCTSOptimizer(
        MCTSConfig(max_expansions=max_expansions, num_thread=num_thread, seed=0)
    ).search(_request(TransferConstraints(max_total_hit=None, max_opt_transfers=3)))

    assert len(made_up_scores) == max_expansions


def test_result_is_best_completed_plan():
    """The most visited path may not be the best plan."""
    result = MCTSOptimizer(MCTSConfig(max_expansions=15, seed=1)).search(
        _request(TransferConstraints(max_total_hit=None, max_opt_transfers=3))
    )

    assert result.best.total_score == max(p.total_score for p in result.considered)


def test_baseline_is_always_included():
    result = MCTSOptimizer(MCTSConfig(max_expansions=1, seed=0)).search(_request())

    assert result.baseline is not None
    assert result.baseline.is_baseline


def test_small_budget_uses_best_incomplete_plan():
    """The best incomplete plan is used, with no transfers for the rest of it."""
    request = _request(gameweeks=list(range(5, 15)))

    search = mcts._Search(request, MCTSConfig(max_expansions=6, num_thread=1, seed=0))
    result = search.run()

    assert not search.finished
    assert len(result.best) == len(request.gameweeks)
    assert not result.best.is_baseline
    node, value = search.best_unfinished()
    assert result.best.outcomes[: node.depth] == node.plan.outcomes
    assert all(
        outcome.move == GameweekMove() for outcome in result.best.outcomes[node.depth :]
    )
    assert result.best.total_score == pytest.approx(value)


def test_no_legal_moves_returns_baseline():
    """No moves are legal with the most free transfers and --max-transfers 0."""
    request = _request(
        TransferConstraints(max_opt_transfers=0),
        num_free_transfers=5,
    )

    result = MCTSOptimizer(MCTSConfig(seed=0)).search(request)

    assert result.best.is_baseline


def test_seed_is_repeatable_with_one_worker():
    """With several workers, nodes can finish in a different order each time."""
    request = _request(TransferConstraints(max_total_hit=None, max_opt_transfers=3))
    config = MCTSConfig(max_expansions=10, num_thread=1, seed=3)

    first = MCTSOptimizer(config).search(request)
    second = MCTSOptimizer(config).search(request)

    assert [p.label() for p in first.considered] == [
        p.label() for p in second.considered
    ]


def test_workers_run_in_parallel(monkeypatch, made_up_scores):
    """Up to `num_thread` moves are searched at the same time."""
    num_thread = 3
    # no worker can continue until they have all reached this
    barrier = threading.Barrier(num_thread, timeout=10)
    make = mcts.make_best_transfers

    def make_together(request, strategy):
        if len(made_up_scores) < num_thread:
            barrier.wait()
        return make(request, strategy)

    monkeypatch.setattr(mcts, "make_best_transfers", make_together)
    request = _request(TransferConstraints(max_total_hit=None, max_opt_transfers=3))

    MCTSOptimizer(
        MCTSConfig(max_expansions=num_thread, num_thread=num_thread, seed=0)
    ).search(request)

    assert len(made_up_scores) == num_thread


def test_node_is_not_complete_while_workers_are_searching_it():
    """
    The search must wait for all the moves being searched by workers.

    With one gameweek, every move is a complete plan. After the first finishes, all the
    nodes added so far are complete, but others are still being searched.
    """
    request = _request(
        TransferConstraints(max_total_hit=None, max_opt_transfers=3), gameweeks=[5]
    )
    search = mcts._Search(request, MCTSConfig(num_thread=4, seed=0))
    claims = []
    while (claim := search.claim()) is not None:
        claims.append(claim)
    assert len(claims) > 1

    for node, branch in claims[:-1]:
        made = mcts._make_node(
            request, search.config, node.squad, branch[0], 0, search.candidates
        )
        search.complete(node, branch, made)
        assert not search.root.exhausted

    node, branch = claims[-1]
    made = mcts._make_node(
        request, search.config, node.squad, branch[0], 0, search.candidates
    )
    search.complete(node, branch, made)
    assert search.root.exhausted


def test_moves_being_searched_count_as_visits():
    """Moves being searched count as visits, so UCB1 prefers other parts of the tree."""
    search = mcts._Search(_request(), MCTSConfig(num_thread=2, seed=0))
    parent = search.root
    parent.untried = []
    first, second = (
        mcts._Node(parent.squad, parent.plan, 1, 0, parent=parent) for _ in range(2)
    )
    parent.children = [first, second]
    for child in (first, second):
        child.visits, child.total_value = 1, 10.0
    parent.visits = 2
    search.mark_pending(first, 1)

    assert search.ucb(second, parent) > search.ucb(first, parent)


def test_mcts_is_in_transfer_optimizers():
    """It can be used with `--transfer-optimizer mcts`."""
    assert "mcts" in TRANSFER_OPTIMIZERS
    assert isinstance(build_transfer_optimizer("mcts"), MCTSOptimizer)
