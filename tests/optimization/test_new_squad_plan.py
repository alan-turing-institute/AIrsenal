"""Tests for choosing when to play chips with a new squad."""

import pytest

from airsenal.game.enums import Chip
from airsenal.optimization.moves import ChipGameweeks
from airsenal.optimization.new_squad_plan import SquadPeriod, chip_plans, squad_periods

GAMEWEEKS = [1, 2, 3]
W, F, T, B = Chip.WILDCARD, Chip.FREE_HIT, Chip.TRIPLE_CAPTAIN, Chip.BENCH_BOOST


def plans(gameweeks=GAMEWEEKS, season="2526", **chips):
    """The chip in each gameweek, for each plan."""
    return [
        tuple(plan.values())
        for plan in chip_plans(gameweeks, ChipGameweeks(**chips), season)
    ]


@pytest.mark.parametrize(
    ("chips", "expected"),
    [
        ({}, [(None, None, None)]),
        ({"bench_boost": 1}, [(B, None, None)]),
        ({"wildcard": 3, "triple_captain": 2}, [(None, T, W)]),
        # outside the window
        ({"bench_boost": 8}, [(None, None, None)]),
    ],
)
def test_set_gameweeks(chips, expected):
    assert plans(**chips) == expected


def test_any_gameweek():
    """A chip is tried in every gameweek, and never saved as it can't lower a score."""
    assert set(plans(bench_boost=0)) == {
        (B, None, None),
        (None, B, None),
        (None, None, B),
    }


@pytest.mark.parametrize("chip", [W, F])
def test_squad_not_replaced_in_first_gameweek(chip):
    assert set(plans(**{str(chip): 0})) == {(None, chip, None), (None, None, chip)}
    assert plans(**{str(chip): 1}) == [(None, None, None)]


def test_set_and_any_gameweek_together():
    """Only one chip can be played in a gameweek."""
    assert set(plans(free_hit=2, triple_captain=0)) == {(T, F, None), (None, F, T)}


def test_all_chips_in_any_gameweek():
    options = plans(wildcard=0, free_hit=0, triple_captain=0, bench_boost=0)

    assert len(options) == len(set(options))
    for plan in options:
        assert len(set(plan)) == len(plan)
        # the first gameweek is only empty if the chips allowed in it are played later
        assert plan[0] in (T, B) or set(plan[1:]) == {T, B}
        assert None not in plan[1:]


def test_fewer_chips_than_possible():
    """This only leaves out plans that could play another chip in the same gameweeks."""
    # There is no chip left to play in the first gameweek of (None, B, W), but the
    # second plays as many chips as it can without moving the bench boost.
    options = plans(gameweeks=[1, 2], wildcard=0, bench_boost=0)
    assert set(options) == {(B, W), (None, B)}


def test_chips_already_played():
    played = ((1, B),)
    assert plans([2, 3], bench_boost=0, played=played) == [(None, None)]


def test_each_chip_is_played_once():
    """Even if the window is in both halves of the season."""
    for plan in plans([19, 20], bench_boost=0):
        assert plan.count(B) == 1


def test_heuristic_plays_no_chips():
    """The heuristic needs a squad, and the other settings are ignored if it is on."""
    assert plans(bench_boost=1, heuristic=True) == [(None, None, None)]


@pytest.mark.parametrize(
    ("plan", "expected"),
    [
        ((None, None, None), [SquadPeriod((1, 2, 3))]),
        ((B, None, T), [SquadPeriod((1, 2, 3), 1, 3)]),
        ((None, W, B), [SquadPeriod((1,)), SquadPeriod((2, 3), 3)]),
        ((T, F, None), [SquadPeriod((1, 3), None, 1), SquadPeriod((2,))]),
        ((None, F, W), [SquadPeriod((1,)), SquadPeriod((3,)), SquadPeriod((2,))]),
    ],
    ids=["no chips", "same squad", "wildcard", "free hit", "both"],
)
def test_squad_periods(plan, expected):
    """A wildcard starts a new squad, and a free hit is a squad for one gameweek."""
    assert squad_periods(dict(zip(GAMEWEEKS, plan, strict=True))) == expected
