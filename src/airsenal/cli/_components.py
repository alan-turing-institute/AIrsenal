"""Creating pipeline settings from flags that are shared by several commands."""

from airsenal.optimization.moves import ChipGameweeks
from airsenal.optimization.protocols import TransferConstraints
from airsenal.optimization.squad_score import SquadScoringConfig
from airsenal.squad.squad import SubWeights


def chip_gameweeks(
    wildcard_gameweek: int | None,
    free_hit_gameweek: int | None,
    triple_captain_gameweek: int | None,
    bench_boost_gameweek: int | None,
    heuristic: bool | None = None,
) -> ChipGameweeks:
    """
    When to play each chip, from the command-line flags.

    Args:
        heuristic: If None, use the heuristic unless any of the gameweeks was given.
    """
    gameweeks = (
        wildcard_gameweek,
        free_hit_gameweek,
        triple_captain_gameweek,
        bench_boost_gameweek,
    )
    if heuristic is None:
        heuristic = all(gameweek is None for gameweek in gameweeks)
    wildcard, free_hit, triple_captain, bench_boost = (
        -1 if gameweek is None else gameweek for gameweek in gameweeks
    )
    return ChipGameweeks(
        wildcard=wildcard,
        free_hit=free_hit,
        triple_captain=triple_captain,
        bench_boost=bench_boost,
        heuristic=heuristic,
    )


def transfer_constraints(
    max_hit: int, allow_unused: bool, max_transfers: int, each_chip_once: bool
) -> TransferConstraints:
    return TransferConstraints(
        max_total_hit=max_hit,
        allow_unused_transfers=allow_unused,
        max_opt_transfers=max_transfers,
        each_chip_once=each_chip_once,
    )


def squad_scoring(
    subs: bool, budget: int = SquadScoringConfig.budget
) -> SquadScoringConfig:
    """Scoring that counts substitutes' points only if `subs` is set."""
    return SquadScoringConfig(
        sub_weights=SubWeights() if subs else SubWeights.none(), budget=budget
    )
