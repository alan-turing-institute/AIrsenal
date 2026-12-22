"""
Tests for the moves considered by the tree search, and the total number of plans.

These use `next_gameweek_transfers` and `count_expected_outputs`.
"""

import pytest

from airsenal.game.enums import Chip
from airsenal.optimization.moves import (
    MAX_FREE_TRANSFERS,
    ChipSchedule,
    GameweekChips,
)
from airsenal.optimization.transfer_optimizers.branches import (
    count_expected_outputs,
    next_gameweek_transfers,
    transfer_counts,
)
from airsenal.optimization.transfer_optimizers.tree_search import TreeSearchConfig


def as_labels(
    results: list[tuple],
) -> list[tuple]:
    """
    Replace the GameweekMove in each result with its short label.

    The labels ("W", "T2", "0") make the tests easier to read.
    """
    return [(move.label(), *rest) for move, *rest in results]


def test_next_gameweek_transfers_no_chips_no_constraints():
    # First week (blank starting strat with 1 free transfer available)
    free_transfers, hit_so_far = 1, 0
    # No chips or constraints
    actual = as_labels(
        next_gameweek_transfers(
            free_transfers,
            hit_so_far,
            max_total_hit=None,
            allow_unused_transfers=True,
            max_opt_transfers=2,
        )
    )
    # (no. transfers, free transfers next week, total points hit, points hit this gw)
    expected = [("0", 2, 0, 0), ("1", 1, 0, 0), ("2", 1, 4, 4)]
    assert actual == expected


def test_next_gameweek_transfers_no_free_transfers_available():
    # First week (blank starting strat with no free transfer available)
    free_transfers, hit_so_far = 0, 0
    # No chips or constraints
    actual = as_labels(
        next_gameweek_transfers(
            free_transfers,
            hit_so_far,
            max_total_hit=None,
            allow_unused_transfers=True,
            max_opt_transfers=2,
        )
    )
    # (no. transfers, free transfers next week, total points hit, points hit this gw)
    expected = [("0", 1, 0, 0), ("1", 1, 4, 4), ("2", 1, 8, 8)]
    assert actual == expected


def test_next_gameweek_transfers_with_hits_already_taken():
    # First week (blank starting strat with 4 points hits already taken)
    free_transfers, hit_so_far = 1, 4
    # No chips or constraints
    actual = as_labels(
        next_gameweek_transfers(
            free_transfers,
            hit_so_far,
            max_total_hit=None,
            allow_unused_transfers=True,
            max_opt_transfers=2,
        )
    )
    # (no. transfers, free transfers next week, total points hit, points hit this gw)
    expected = [("0", 2, 4, 0), ("1", 1, 4, 0), ("2", 1, 8, 4)]
    assert actual == expected


def test_next_gameweek_transfers_no_chips_no_constraints_max5():
    # First week (blank starting strat with 1 free transfer available)
    free_transfers, hit_so_far = 1, 0
    # No chips or constraints
    actual = as_labels(
        next_gameweek_transfers(
            free_transfers,
            hit_so_far,
            max_total_hit=None,
            allow_unused_transfers=True,
            max_opt_transfers=5,
        )
    )
    # (no. transfers, free transfers next week, total points hit, points hit this gw)
    expected = [
        ("0", 2, 0, 0),
        ("1", 1, 0, 0),
        ("2", 1, 4, 4),
        ("3", 1, 8, 8),
        ("4", 1, 12, 12),
        ("5", 1, 16, 16),
    ]
    assert actual == expected


def test_next_gameweek_transfers_any_chip_no_constraints():
    # All chips, no constraints
    free_transfers, hit_so_far = 1, 0
    actual = as_labels(
        next_gameweek_transfers(
            free_transfers,
            hit_so_far,
            max_total_hit=None,
            allow_unused_transfers=True,
            max_opt_transfers=2,
            chips=GameweekChips(
                chips_allowed=(
                    Chip.WILDCARD,
                    Chip.FREE_HIT,
                    Chip.BENCH_BOOST,
                    Chip.TRIPLE_CAPTAIN,
                )
            ),
        )
    )
    expected = [
        ("0", 2, 0, 0),
        ("1", 1, 0, 0),
        ("2", 1, 4, 4),
        ("W", 1, 0, 0),
        ("F", 1, 0, 0),
        ("B0", 2, 0, 0),
        ("B1", 1, 0, 0),
        ("B2", 1, 4, 4),
        ("T0", 2, 0, 0),
        ("T1", 1, 0, 0),
        ("T2", 1, 4, 4),
    ]
    assert actual == expected


def test_next_gameweek_transfers_any_chip_no_constraints_max5():
    # All chips, no constraints
    free_transfers, hit_so_far = 1, 0
    actual = as_labels(
        next_gameweek_transfers(
            free_transfers,
            hit_so_far,
            max_total_hit=None,
            allow_unused_transfers=True,
            max_opt_transfers=5,
            chips=GameweekChips(
                chips_allowed=(
                    Chip.WILDCARD,
                    Chip.FREE_HIT,
                    Chip.BENCH_BOOST,
                    Chip.TRIPLE_CAPTAIN,
                )
            ),
        )
    )
    expected = [
        ("0", 2, 0, 0),
        ("1", 1, 0, 0),
        ("2", 1, 4, 4),
        ("3", 1, 8, 8),
        ("4", 1, 12, 12),
        ("5", 1, 16, 16),
        ("W", 1, 0, 0),
        ("F", 1, 0, 0),
        ("B0", 2, 0, 0),
        ("B1", 1, 0, 0),
        ("B2", 1, 4, 4),
        ("B3", 1, 8, 8),
        ("B4", 1, 12, 12),
        ("B5", 1, 16, 16),
        ("T0", 2, 0, 0),
        ("T1", 1, 0, 0),
        ("T2", 1, 4, 4),
        ("T3", 1, 8, 8),
        ("T4", 1, 12, 12),
        ("T5", 1, 16, 16),
    ]
    assert actual == expected


def test_next_gameweek_transfers_no_chips_zero_hit():
    # No points hits
    free_transfers, hit_so_far = 1, 0
    actual = as_labels(
        next_gameweek_transfers(
            free_transfers,
            hit_so_far,
            max_total_hit=0,
            allow_unused_transfers=True,
            max_opt_transfers=2,
        )
    )
    expected = [("0", 2, 0, 0), ("1", 1, 0, 0)]
    assert actual == expected


def test_next_gameweek_transfers_no_chips_zero_hit_max5():
    # No points hits
    free_transfers, hit_so_far = 1, 0
    actual = as_labels(
        next_gameweek_transfers(
            free_transfers,
            hit_so_far,
            max_total_hit=0,
            allow_unused_transfers=True,
            max_opt_transfers=5,
        )
    )
    expected = [("0", 2, 0, 0), ("1", 1, 0, 0)]
    assert actual == expected


def test_next_gameweek_transfers_2ft_no_unused():
    # 2 free transfers available, no wasted transfers
    free_transfers, hit_so_far = 2, 0
    actual = as_labels(
        next_gameweek_transfers(
            free_transfers,
            hit_so_far,
            max_total_hit=None,
            allow_unused_transfers=False,
            max_opt_transfers=2,
            max_free_transfers=2,
        )
    )
    expected = [("1", 2, 0, 0), ("2", 1, 0, 0)]
    assert actual == expected


def test_next_gameweek_transfers_5ft_no_unused_max5():
    # 5 free transfers available, no wasted transfers
    free_transfers, hit_so_far = 5, 0
    actual = as_labels(
        next_gameweek_transfers(
            free_transfers,
            hit_so_far,
            max_total_hit=None,
            allow_unused_transfers=False,
            max_opt_transfers=5,
            max_free_transfers=5,
        )
    )
    expected = [
        ("1", 5, 0, 0),
        ("2", 4, 0, 0),
        ("3", 3, 0, 0),
        ("4", 2, 0, 0),
        ("5", 1, 0, 0),
    ]
    assert actual == expected


def test_next_gameweek_transfers_3ft_no_hit_max5():
    # 3 free transfers available, no hits, no wasted transfers
    free_transfers, hit_so_far = 3, 0
    actual = as_labels(
        next_gameweek_transfers(
            free_transfers,
            hit_so_far,
            max_total_hit=0,
            allow_unused_transfers=False,
            max_opt_transfers=5,
            max_free_transfers=5,
        )
    )
    expected = [("0", 4, 0, 0), ("1", 3, 0, 0), ("2", 2, 0, 0), ("3", 1, 0, 0)]
    assert actual == expected


def test_next_gameweek_transfers_chips_already_used():
    # Chips allowed but previously used
    free_transfers, hit_so_far = 1, 0
    chips_played = [
        Chip.WILDCARD,
        Chip.FREE_HIT,
        Chip.BENCH_BOOST,
        Chip.TRIPLE_CAPTAIN,
    ]
    actual = as_labels(
        next_gameweek_transfers(
            free_transfers,
            hit_so_far,
            chips_played,
            max_total_hit=None,
            allow_unused_transfers=True,
            max_opt_transfers=2,
            # every chip is allowed, but they have all been played already
            chips=GameweekChips(
                chips_allowed=(
                    Chip.WILDCARD,
                    Chip.FREE_HIT,
                    Chip.BENCH_BOOST,
                    Chip.TRIPLE_CAPTAIN,
                )
            ),
        )
    )
    expected = [("0", 2, 0, 0), ("1", 1, 0, 0), ("2", 1, 4, 4)]
    assert actual == expected


def test_next_gameweek_transfers_play_wildcard():
    free_transfers, hit_so_far = 1, 0
    actual = as_labels(
        next_gameweek_transfers(
            free_transfers,
            hit_so_far,
            max_total_hit=None,
            allow_unused_transfers=True,
            max_opt_transfers=2,
            chips=GameweekChips(Chip.WILDCARD),
        )
    )
    expected = [("W", 1, 0, 0)]
    assert actual == expected


def test_next_gameweek_transfers_2ft_allow_wildcard():
    free_transfers, hit_so_far = 2, 0
    actual = as_labels(
        next_gameweek_transfers(
            free_transfers,
            hit_so_far,
            max_total_hit=None,
            allow_unused_transfers=True,
            max_opt_transfers=2,
            chips=GameweekChips(chips_allowed=(Chip.WILDCARD,)),
            max_free_transfers=2,
        )
    )
    expected = [("0", 2, 0, 0), ("1", 2, 0, 0), ("2", 1, 0, 0), ("W", 2, 0, 0)]
    assert actual == expected


def test_next_gameweek_transfers_5ft_allow_wildcard():
    free_transfers, hit_so_far = 5, 0
    actual = as_labels(
        next_gameweek_transfers(
            free_transfers,
            hit_so_far,
            max_total_hit=None,
            allow_unused_transfers=True,
            max_opt_transfers=5,
            chips=GameweekChips(chips_allowed=(Chip.WILDCARD,)),
            max_free_transfers=5,
        )
    )
    expected = [
        ("0", 5, 0, 0),
        ("1", 5, 0, 0),
        ("2", 4, 0, 0),
        ("3", 3, 0, 0),
        ("4", 2, 0, 0),
        ("5", 1, 0, 0),
        ("W", 5, 0, 0),
    ]
    assert actual == expected


def test_next_gameweek_transfers_2ft_allow_wildcard_no_unused():
    free_transfers, hit_so_far = 2, 0
    actual = as_labels(
        next_gameweek_transfers(
            free_transfers,
            hit_so_far,
            max_total_hit=None,
            allow_unused_transfers=False,
            max_opt_transfers=2,
            chips=GameweekChips(chips_allowed=(Chip.WILDCARD,)),
            max_free_transfers=2,
        )
    )
    expected = [("1", 2, 0, 0), ("2", 1, 0, 0), ("W", 2, 0, 0)]
    assert actual == expected


def test_next_gameweek_transfers_2ft_play_wildcard():
    free_transfers, hit_so_far = 2, 0
    actual = as_labels(
        next_gameweek_transfers(
            free_transfers,
            hit_so_far,
            max_total_hit=None,
            allow_unused_transfers=True,
            max_opt_transfers=2,
            chips=GameweekChips(Chip.WILDCARD),
        )
    )
    expected = [("W", 2, 0, 0)]
    assert actual == expected


def test_next_gameweek_transfers_2ft_play_bench_boost_no_unused():
    free_transfers, hit_so_far = 2, 0
    actual = as_labels(
        next_gameweek_transfers(
            free_transfers,
            hit_so_far,
            max_total_hit=None,
            allow_unused_transfers=False,
            max_opt_transfers=2,
            chips=GameweekChips(Chip.BENCH_BOOST),
            max_free_transfers=2,
        )
    )
    expected = [("B1", 2, 0, 0), ("B2", 1, 0, 0)]
    assert actual == expected


def test_next_gameweek_transfers_play_triple_captain_max_transfers_3():
    free_transfers, hit_so_far = 1, 0
    actual = as_labels(
        next_gameweek_transfers(
            free_transfers,
            hit_so_far,
            max_total_hit=None,
            allow_unused_transfers=True,
            max_opt_transfers=3,
            chips=GameweekChips(Chip.TRIPLE_CAPTAIN),
        )
    )
    expected = [("T0", 2, 0, 0), ("T1", 1, 0, 0), ("T2", 1, 4, 4), ("T3", 1, 8, 8)]
    assert actual == expected


def test_count_expected_outputs_no_chips_no_constraints():
    # No constraints or chips, expect 3**n_gameweeks strategies
    count, _ = count_expected_outputs(
        3,
        free_transfers=1,
        max_total_hit=None,
        allow_unused_transfers=True,
        gameweek=1,
        max_opt_transfers=2,
        chip_schedule=ChipSchedule(),
    )
    assert count == 3**3


def test_count_expected_outputs_no_chips_no_constraints_max5():
    # No constraints or chips, expect 6**n_gameweeks strategies (0 to 5 transfers
    # each week)
    count, _ = count_expected_outputs(
        3,
        free_transfers=1,
        max_total_hit=None,
        allow_unused_transfers=True,
        gameweek=1,
        max_opt_transfers=5,
        chip_schedule=ChipSchedule(),
    )
    assert count == 6**3


def test_count_expected_outputs_no_chips_zero_hit():
    """
    Max hit 0.

    Include:
    (0, 0, 0), (0, 0, 1), (0, 0, 2), (0, 1, 0), (0, 1, 1), (0, 1, 2),
    (0, 2, 0), (0, 2, 1), (1, 0, 0), (1, 0, 1), (1, 0, 2), (1, 1, 0), (1, 1, 1)
    Exclude:
    (0, 2, 2), (1, 1, 2), (1, 2, 0), (1, 2, 1), (1, 2, 2), (2, 0, 0), (2, 0, 1),
    (2, 0, 2), (2, 1, 0), (2, 1, 1), (2, 1, 2), (2, 2, 0), (2, 2, 1), (2, 2, 2)
    """
    count, _ = count_expected_outputs(
        3,
        free_transfers=1,
        max_total_hit=0,
        gameweek=1,
        allow_unused_transfers=True,
        max_opt_transfers=2,
        chip_schedule=ChipSchedule(),
    )
    assert count == 13


def test_count_expected_outputs_no_chips_zero_hit_max5():
    """
    Max hit 0, max 5 transfers.

    Adds (0, 0, 3) to the strategies of
    test_count_expected_outputs_no_chips_zero_hit above.
    """
    count, _ = count_expected_outputs(
        3,
        free_transfers=1,
        max_total_hit=0,
        gameweek=1,
        allow_unused_transfers=True,
        max_opt_transfers=5,
        chip_schedule=ChipSchedule(),
    )
    assert count == 14


def test_count_expected_outputs_no_chips_2ft_no_unused():
    """
    Start with 2 free transfers, none allowed to go unused.

    Include:
    (0, 0, 0), (1, 1, 1), (1, 1, 2), (1, 2, 0), (1, 2, 1), (1, 2, 2), (2, 0, 1),
    (2, 0, 2), (2, 1, 0), (2, 1, 1), (2, 1, 2), (2, 2, 0), (2, 2, 1), (2, 2, 2)
    Exclude:
    (0, 0, 1), (0, 0, 2), (0, 1, 0), (0, 1, 1), (0, 1, 2), (0, 2, 0), (0, 2, 1),
    (0, 2, 2), (1, 0, 0), (1, 0, 1), (1, 0, 2), (1, 1, 0), (2, 0, 0)
    """
    count, _ = count_expected_outputs(
        3,
        free_transfers=2,
        max_total_hit=None,
        allow_unused_transfers=False,
        gameweek=1,
        max_opt_transfers=2,
        max_free_transfers=2,
    )
    assert count == 14


def test_count_expected_outputs_no_chips_5ft_no_unused_max5():
    """
    Start with 5 free transfers over 2 weeks, none allowed to go unused.

    Include:
    (0, 0),
    (1, 1), (1, 2), (1, 3), (1, 4), (1, 5),
    (2, 0), (2, 1), (2, 2), (2, 3), (2, 4), (2, 5),
    (3, 0), (3, 1), (3, 2), (3, 3), (3, 4), (3, 5),
    (4, 0), (4, 1), (4, 2), (4, 3), (4, 4), (4, 5),
    (5, 0), (5, 1), (5, 2), (5, 3), (5, 4), (5, 5),
    """
    count, _ = count_expected_outputs(
        2,
        free_transfers=5,
        max_total_hit=None,
        allow_unused_transfers=False,
        gameweek=1,
        max_opt_transfers=5,
        max_free_transfers=5,
    )
    assert count == 30


def test_count_expected_wildcard_allowed_no_constraints():
    """
    Wildcard over 2 weeks, no constraints.

    Strategies:
    (0, 0), (0, 1), (0, 2), (0, 'W'), (1, 0), (1, 1), (1, 2), (1, 'W'), (2, 0),
    (2, 1), (2, 2), (2, 'W'), ('W', 0), ('W', 1), ('W', 2)
    """
    count, _ = count_expected_outputs(
        2,
        free_transfers=1,
        max_total_hit=None,
        allow_unused_transfers=True,
        gameweek=1,
        max_opt_transfers=2,
        chip_schedule=ChipSchedule.from_gameweeks([1, 2, 3], {Chip.WILDCARD: 0}),
    )
    assert count == 15


def test_count_expected_bench_boost_allowed_no_constraints():
    """
    Bench boost over 2 weeks, no constraints.

    Strategies:
    (0, 0), (0, 1), (0, 2), (0, 'B0'), (0, 'B1'), (0, 'B2'), (1, 0), (1, 1), (1, 2),
    (1, 'B0'), (1, 'B1'), (1, 'B2'), (2, 0), (2, 1), (2, 2), (2, 'B0'), (2, 'B1'),
    (2, 'B2'), ('B0', 0), ('B0', 1), ('B0', 2), ('B1', 0), ('B1', 1), ('B1', 2),
    ('B2', 0), ('B2', 1), ('B2', 2),
    """
    count, _ = count_expected_outputs(
        2,
        free_transfers=1,
        max_total_hit=None,
        allow_unused_transfers=True,
        gameweek=1,
        max_opt_transfers=2,
        chip_schedule=ChipSchedule.from_gameweeks([1, 2, 3], {Chip.BENCH_BOOST: 0}),
    )
    assert count == 27


def test_count_expected_play_wildcard_no_constraints():
    """
    Wildcard forced in the first week.

    Strategies: ("W", 0), ("W", 1), ("W", 2).

    These don't include the baseline (no transfers in any gameweek), which is counted
    separately, so there are four strategies in total.
    """
    count, baseline_excluded = count_expected_outputs(
        2,
        free_transfers=1,
        max_total_hit=None,
        allow_unused_transfers=True,
        gameweek=1,
        max_opt_transfers=2,
        chip_schedule=ChipSchedule.from_gameweeks([1, 2], {Chip.WILDCARD: 1}),
    )
    assert (count, baseline_excluded) == (4, True)


def test_count_expected_play_free_hit_no_unused():
    """
    Free hit forced in the first week, 2 free transfers, none unused.

    Strategies: ("F", 1), ("F", 2), plus the separately-counted (0, 0) baseline.
    """
    count, baseline_excluded = count_expected_outputs(
        2,
        free_transfers=2,
        max_total_hit=None,
        allow_unused_transfers=False,
        gameweek=1,
        max_opt_transfers=2,
        chip_schedule=ChipSchedule.from_gameweeks([1, 2], {Chip.FREE_HIT: 1}),
    )
    assert (count, baseline_excluded) == (4, True)


def test_next_gameweek_transfers_no_legal_moves():
    """
    There are no legal moves with the most free transfers and --max-transfers 0.

    `allow_unused_transfers=False` means a transfer must be made if a free transfer
    would be wasted, but `max_opt_transfers=0` doesn't allow any.
    """
    assert (
        next_gameweek_transfers(
            MAX_FREE_TRANSFERS,
            0,
            allow_unused_transfers=False,
            max_opt_transfers=0,
        )
        == []
    )


def test_count_expected_outputs_no_legal_moves():
    """
    Making no transfers is still a plan, so the count is one.

    This happens with `airsenal run --max-transfers 0` if an entry has the maximum
    number of free transfers. The count is used for the progress bar.
    """
    count, baseline_excluded = count_expected_outputs(
        2,
        free_transfers=MAX_FREE_TRANSFERS,
        gameweek=1,
        allow_unused_transfers=False,
        max_opt_transfers=0,
    )
    # the baseline is not in the tree, so the search calculates it separately
    assert (count, baseline_excluded) == (1, True)


# ------------------- branching on fewer transfer counts -------------------


@pytest.mark.parametrize(
    ("free_transfers", "fewest", "most", "expected"),
    [
        (1, 0, 5, [0, 1, 2]),
        (3, 0, 5, [0, 1, 2, 3]),
        (5, 1, 5, [1, 2, 5]),
        # more free transfers than the maximum allowed
        (5, 0, 3, [0, 1, 2]),
        (0, 0, 5, [0, 1, 2]),
    ],
)
def test_transfer_counts(free_transfers, fewest, most, expected):
    assert (
        transfer_counts(free_transfers, fewest, most, every_transfer_count=False)
        == expected
    )


@pytest.mark.parametrize("free_transfers", range(6))
@pytest.mark.parametrize("fewest", [0, 1])
def test_transfer_counts_same_with_max_two_transfers(free_transfers, fewest):
    """So this makes no difference with the default --max-transfers of 2."""
    assert transfer_counts(
        free_transfers, fewest, 2, every_transfer_count=False
    ) == transfer_counts(free_transfers, fewest, 2)


def test_next_gameweek_transfers_without_every_transfer_count():
    actual = as_labels(
        next_gameweek_transfers(
            4,
            0,
            max_total_hit=None,
            allow_unused_transfers=True,
            max_opt_transfers=5,
            max_free_transfers=5,
            every_transfer_count=False,
        )
    )
    assert [label for label, *_ in actual] == ["0", "1", "2", "4"]


def test_count_expected_outputs_matches_search():
    """The count must match the number of plans in the search."""
    count, _ = count_expected_outputs(
        2,
        free_transfers=1,
        max_total_hit=None,
        allow_unused_transfers=True,
        gameweek=1,
        max_opt_transfers=5,
        chip_schedule=ChipSchedule(),
        every_transfer_count=False,
    )
    # 0, 1 or 2 transfers, leaving 2, 1 or 1 free transfers for the second gameweek
    assert count == 3 * 3


def test_every_transfer_count_is_false_by_default():
    assert TreeSearchConfig().every_transfer_count is False


# ------------------- chips across the two halves of a season -------------------


@pytest.mark.parametrize("season", ["2425", "2526"])
def test_wildcard_available_again_in_second_half(season):
    """
    In every season you get a wildcard for each half.

    There is one gameweek from each half, and --max-transfers is 0, so the plans are
    (0, 0), (0, W), (W, 0) and (W, W).
    """
    count, _ = count_expected_outputs(
        2,
        free_transfers=1,
        max_total_hit=None,
        allow_unused_transfers=True,
        gameweek=19,
        max_opt_transfers=0,
        chip_schedule=ChipSchedule.from_gameweeks([19, 20], {Chip.WILDCARD: 0}),
        season=season,
    )
    assert count == 4


@pytest.mark.parametrize(("season", "expected"), [("2526", 4), ("2425", 3)])
def test_bench_boost_available_again_in_second_half_from_2526(season, expected):
    """(0, 0), (0, B0) and (B0, 0), and also (B0, B0) if there are two."""
    count, _ = count_expected_outputs(
        2,
        free_transfers=1,
        max_total_hit=None,
        allow_unused_transfers=True,
        gameweek=19,
        max_opt_transfers=0,
        chip_schedule=ChipSchedule.from_gameweeks([19, 20], {Chip.BENCH_BOOST: 0}),
        season=season,
    )
    assert count == expected


def test_chip_can_only_be_played_once_per_half():
    count, _ = count_expected_outputs(
        2,
        free_transfers=1,
        max_total_hit=None,
        allow_unused_transfers=True,
        gameweek=5,
        max_opt_transfers=0,
        chip_schedule=ChipSchedule.from_gameweeks([5, 6], {Chip.WILDCARD: 0}),
        season="2526",
    )
    # (0, 0), (0, W), (W, 0)
    assert count == 3


@pytest.mark.parametrize(
    ("played_in", "window_start", "expected"),
    [
        # already played in the same half, so no wildcard is available
        (5, 6, 1),
        # played in the first half, so there is another for the second half
        (18, 20, 2),
    ],
)
def test_chip_already_played_is_not_available(played_in, window_start, expected):
    """For one gameweek with --max-transfers 0, the plans are (0) and maybe (W)."""
    count, _ = count_expected_outputs(
        1,
        free_transfers=1,
        max_total_hit=None,
        allow_unused_transfers=True,
        gameweek=window_start,
        max_opt_transfers=0,
        chip_schedule=ChipSchedule.from_gameweeks([window_start], {Chip.WILDCARD: 0}),
        season="2526",
        chips_played=[(played_in, Chip.WILDCARD)],
    )
    assert count == expected


@pytest.mark.parametrize("chip", [Chip.WILDCARD, Chip.BENCH_BOOST])
def test_each_chip_once_with_gameweeks_in_both_halves(chip):
    """The plans are (0, 0), (0, chip) and (chip, 0), but not (chip, chip)."""
    count, _ = count_expected_outputs(
        2,
        free_transfers=1,
        max_total_hit=None,
        allow_unused_transfers=True,
        gameweek=19,
        max_opt_transfers=0,
        chip_schedule=ChipSchedule.from_gameweeks([19, 20], {chip: 0}),
        season="2526",
        each_chip_once=True,
    )
    assert count == 3


def test_each_chip_once_ignores_chips_already_played():
    """The first half's wildcard was played earlier, so the plans are (0) and (W)."""
    count, _ = count_expected_outputs(
        1,
        free_transfers=1,
        max_total_hit=None,
        allow_unused_transfers=True,
        gameweek=20,
        max_opt_transfers=0,
        chip_schedule=ChipSchedule.from_gameweeks([20], {Chip.WILDCARD: 0}),
        season="2526",
        chips_played=[(18, Chip.WILDCARD)],
        each_chip_once=True,
    )
    assert count == 2
