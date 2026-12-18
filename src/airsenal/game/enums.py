"""Positions and chips."""

from enum import StrEnum


class Position(StrEnum):
    """A position AIrsenal models a player in."""

    GKP = "GKP"
    DEF = "DEF"
    MID = "MID"
    FWD = "FWD"

    @classmethod
    def back_to_front(cls) -> tuple["Position", ...]:
        return (cls.GKP, cls.DEF, cls.MID, cls.FWD)

    @classmethod
    def front_to_back(cls) -> tuple["Position", ...]:
        return tuple(reversed(cls.back_to_front()))

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Position):
            msg = f"Cannot compare Position with {type(other).__name__} object"
            raise TypeError(msg)
        return self.back_to_front().index(self) < self.back_to_front().index(other)


class Chip(StrEnum):
    """An FPL chip."""

    WILDCARD = "wildcard"
    FREE_HIT = "free_hit"
    BENCH_BOOST = "bench_boost"
    TRIPLE_CAPTAIN = "triple_captain"

    @property
    def rebuilds_squad(self) -> bool:
        """Whether playing this chip replaces the squad rather than transferring."""
        return self in (Chip.WILDCARD, Chip.FREE_HIT)
