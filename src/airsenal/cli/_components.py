"""Creating pipeline settings from flags that are shared by several commands."""

from airsenal.optimization.moves import ChipGameweeks
from airsenal.optimization.protocols import TransferConstraints
from airsenal.optimization.squad_score import SquadScoringConfig
from airsenal.squad.squad import SubWeights


def chip_gameweeks(
    wildcard_gameweek: int,
    free_hit_gameweek: int,
    triple_captain_gameweek: int,
    bench_boost_gameweek: int,
    heuristic: bool = False,
) -> ChipGameweeks:
    return ChipGameweeks(
        wildcard=wildcard_gameweek,
        free_hit=free_hit_gameweek,
        triple_captain=triple_captain_gameweek,
        bench_boost=bench_boost_gameweek,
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
