"""
How many of each chip are available in a season, and when they can be played.

There are two wildcards each season: one to use by `FIRST_HALF_LAST_GAMEWEEK`, and
one for the rest of the season. From the `EVERY_CHIP_TWICE_FROM` season onwards this
is also true for all the other chips. Before then there was only one of each, which
could be played at any point in the season.
"""

from collections.abc import Iterable

from airsenal.game.enums import Chip
from airsenal.game.season import season_str_to_year

FIRST_HALF_LAST_GAMEWEEK = 19
EVERY_CHIP_TWICE_FROM = "2526"


def comes_twice(chip: Chip, season: str) -> bool:
    """Whether there is one of `chip` for each half of the season."""
    return chip is Chip.WILDCARD or season_str_to_year(season) >= season_str_to_year(
        EVERY_CHIP_TWICE_FROM
    )


def season_half(gameweek: int) -> int:
    """1 for the first half of the season, 2 for the second."""
    return 1 if gameweek <= FIRST_HALF_LAST_GAMEWEEK else 2


def chips_used_up(
    chips_played: Iterable[tuple[int, Chip | None]],
    gameweek: int,
    season: str,
    *,
    once_from: int | None = None,
) -> tuple[Chip, ...]:
    """
    The chips that can't be played in `gameweek` because they have been used already.

    If `once_from` is given, chips played in that gameweek or later can't be played
    again, even in the other half of the season.

    Args:
        chips_played: (gameweek, chip) for each gameweek played so far, with None if
            no chip was played.
    """
    return tuple(
        chip
        for played_in, chip in chips_played
        if chip is not None
        and (
            not comes_twice(chip, season)
            or season_half(played_in) == season_half(gameweek)
            or (once_from is not None and played_in >= once_from)
        )
    )
