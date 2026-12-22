"""Creating a pipeline from flags that are shared by several commands."""

from dataclasses import replace

from airsenal.cli._option_groups import PredictionOptions, TransferOptions
from airsenal.optimization.moves import ChipGameweeks
from airsenal.optimization.protocols import TransferConstraints
from airsenal.optimization.squad_optimizers import build_squad_optimizer
from airsenal.optimization.squad_score import SquadScoringConfig
from airsenal.optimization.transfer_optimizers import build_transfer_optimizer
from airsenal.pipeline import AIrsenalPipeline, PipelineSettings
from airsenal.prediction.point_components import PointsConfig
from airsenal.prediction.points_models import build_points_model
from airsenal.prediction.protocols import PointsModel
from airsenal.squad.squad import SubWeights


def build_pipeline(
    settings: PipelineSettings,
    prediction: PredictionOptions | None = None,
    transfers: TransferOptions | None = None,
    *,
    profile: bool = False,
) -> AIrsenalPipeline:
    """
    The pipeline for a command, from the groups of options it has.

    Args:
        settings: The chips and free transfers in this are replaced by those in
            `transfers`.
        prediction: The defaults if None, for a command that doesn't predict points.
        transfers: The defaults if None, for a command that doesn't optimize transfers.
    """
    prediction = prediction or PredictionOptions()
    transfers = transfers or TransferOptions()
    return AIrsenalPipeline(
        points_model=points_model(prediction),
        transfer_optimizer=build_transfer_optimizer(
            transfers.transfer_optimizer,
            num_thread=transfers.num_thread,
            num_iterations=transfers.num_iterations,
            max_expansions=transfers.max_expansions,
            profile=profile,
        ),
        squad_optimizer=build_squad_optimizer(
            transfers.squad_optimizer,
            num_generations=transfers.num_generations,
            population_size=transfers.population_size,
        ),
        constraints=transfer_constraints(
            transfers.max_hit,
            transfers.allow_unused,
            transfers.max_transfers,
            transfers.each_chip_once,
        ),
        scoring=squad_scoring(transfers.subs),
        settings=replace(
            settings,
            num_free_transfers=transfers.num_free_transfers,
            chips=chip_gameweeks(
                transfers.wildcard_gameweek,
                transfers.free_hit_gameweek,
                transfers.triple_captain_gameweek,
                transfers.bench_boost_gameweek,
                heuristic=transfers.chip_heuristic,
            ),
        ),
    )


def points_model(prediction: PredictionOptions) -> PointsModel:
    """The points model, from the command-line flags."""
    points = PointsConfig(
        bonus=prediction.bonus,
        cards=prediction.cards,
        saves=prediction.saves,
        def_con=prediction.def_con,
    )
    return build_points_model(
        prediction.points_model,
        team_model=prediction.team_model,
        player_model=prediction.player_model,
        minutes_model=prediction.minutes_model,
        epsilon=prediction.epsilon,
        # only a model made of components accepts these, even if they are the defaults
        points=None if points == PointsConfig() else points,
    )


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
