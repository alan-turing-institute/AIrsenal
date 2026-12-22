"""
Tests for the whole tree search, with made-up scores.

The worker is a thread rather than a process, as forking isn't safe with pytest on
macOS.
"""

import threading

import pytest

from airsenal.game.enums import Chip
from airsenal.optimization.moves import ChipSchedule
from airsenal.optimization.protocols import (
    Proposal,
    TransferConstraints,
    TransferSearchRequest,
)
from airsenal.optimization.transfer_optimizers import tree_search
from airsenal.optimization.transfer_optimizers.tree_search import (
    TreeSearchConfig,
    search_transfer_tree,
)


class _Squad:
    budget = 0


class _ThreadWorker(threading.Thread):
    exitcode = None

    def __init__(self, target, args):
        super().__init__(target=target, args=args)


@pytest.fixture
def expected_totals(monkeypatch):
    """Score every move as zero, and record how many plans the search expects."""
    totals = []
    count_expected_outputs = tree_search.count_expected_outputs

    def count(*args, **kwargs):
        total, baseline_excluded = count_expected_outputs(*args, **kwargs)
        totals.append(total)
        return total, baseline_excluded

    def make_best_transfers(request, strategy):
        return request.squad, Proposal(request.squad, [], []), 0.0

    monkeypatch.setattr(tree_search, "Process", _ThreadWorker)
    monkeypatch.setattr(tree_search, "count_expected_outputs", count)
    monkeypatch.setattr(tree_search, "make_best_transfers", make_best_transfers)
    return totals


@pytest.mark.parametrize(
    ("constraints", "most"),
    [(TransferConstraints(), 2), (TransferConstraints(each_chip_once=True), 1)],
    ids=["default", "each_chip_once"],
)
def test_max_times_a_chip_is_played_in_a_plan(expected_totals, constraints, most):
    """There is one gameweek from each half, so by default both can be wildcards."""
    gameweeks = [19, 20]
    request = TransferSearchRequest(
        starting_squad=_Squad(),  # ty: ignore[invalid-argument-type]
        gameweeks=gameweeks,
        tag="tag",
        season="2526",
        chip_schedule=ChipSchedule.from_gameweeks(gameweeks, {Chip.WILDCARD: 0}),
        num_free_transfers=1,
        constraints=constraints,
    )

    plans = search_transfer_tree(request, TreeSearchConfig(num_thread=1))

    assert max(plan.chips_played.count(Chip.WILDCARD) for plan in plans) == most
    # the progress bar's total should include every plan
    assert expected_totals == [len(plans)]
