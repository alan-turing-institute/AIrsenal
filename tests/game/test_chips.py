"""Which chips you get twice in a season, and which have already been used."""

import pytest

from airsenal.game.chips import chips_used_up, comes_twice, season_half
from airsenal.game.enums import Chip


@pytest.mark.parametrize(("gameweek", "half"), [(1, 1), (19, 1), (20, 2), (38, 2)])
def test_season_half(gameweek, half):
    assert season_half(gameweek) == half


@pytest.mark.parametrize("season", ["1819", "2425", "2526", "2627"])
def test_every_season_has_two_wildcards(season):
    assert comes_twice(Chip.WILDCARD, season)


@pytest.mark.parametrize("chip", [Chip.FREE_HIT, Chip.BENCH_BOOST, Chip.TRIPLE_CAPTAIN])
@pytest.mark.parametrize(("season", "twice"), [("2425", False), ("2526", True)])
def test_other_chips_come_twice_from_2526(chip, season, twice):
    assert comes_twice(chip, season) is twice


def test_chips_are_available_again_in_second_half():
    played = [(18, Chip.WILDCARD), (19, Chip.BENCH_BOOST)]

    assert chips_used_up(played, 19, "2526") == (Chip.WILDCARD, Chip.BENCH_BOOST)
    assert chips_used_up(played, 20, "2526") == ()


def test_only_wildcard_is_available_again_before_2526():
    played = [(18, Chip.WILDCARD), (19, Chip.BENCH_BOOST)]

    assert chips_used_up(played, 20, "2425") == (Chip.BENCH_BOOST,)


def test_gameweeks_without_chips_use_no_chips():
    assert chips_used_up([(5, None), (6, None)], 7, "2526") == ()


def test_chips_are_not_available_again_if_played_since_once_from():
    """Chips played before `once_from` are still available in the second half."""
    assert chips_used_up([(18, Chip.WILDCARD)], 20, "2526", once_from=18) == (
        Chip.WILDCARD,
    )
    assert chips_used_up([(17, Chip.WILDCARD)], 20, "2526", once_from=18) == ()


def test_free_hits_can_not_be_consecutive():
    played = [(19, Chip.FREE_HIT)]
    assert chips_used_up(played, 20, "2526") == (Chip.FREE_HIT,)
    assert chips_used_up(played, 21, "2526") == ()
