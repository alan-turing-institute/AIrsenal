"""Tests for when the chip heuristic is used, from the command-line flags."""

import inspect

import pytest

from airsenal.cli._components import chip_gameweeks
from airsenal.cli.optimize import transfers
from airsenal.cli.replay import replay
from airsenal.cli.run import run
from airsenal.optimization.moves import ChipGameweeks


def test_heuristic_used_if_no_gameweek_given():
    assert chip_gameweeks(None, None, None, None) == ChipGameweeks(heuristic=True)


@pytest.mark.parametrize("gameweek", [-1, 0, 7])
def test_heuristic_not_used_if_gameweek_given(gameweek):
    """The heuristic would ignore it, even if it is -1 to never play the chip."""
    assert chip_gameweeks(None, gameweek, None, None) == ChipGameweeks(
        free_hit=gameweek
    )


@pytest.mark.parametrize("heuristic", [True, False])
def test_heuristic_flag_overrides_default(heuristic):
    assert chip_gameweeks(None, None, None, None, heuristic).heuristic is heuristic
    assert chip_gameweeks(7, None, None, None, heuristic).heuristic is heuristic


@pytest.mark.parametrize(
    ("command", "default"), [(transfers, None), (run, None), (replay, False)]
)
def test_default_for_each_command(command, default):
    """Replays don't play chips by default, so their results can be compared."""
    parameters = inspect.signature(command).parameters
    assert parameters["chip_heuristic"].default is default
