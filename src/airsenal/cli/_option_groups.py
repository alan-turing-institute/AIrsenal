"""
Groups of options that several commands have, and expanding them into flags.

An option in a group is offered by every command that uses the group, so the commands
can't end up with different options. See `cli/options.py` for the options themselves.
"""

import inspect
from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps

from airsenal.cli import options
from airsenal.optimization.protocols import (
    DEFAULT_MAX_OPT_TRANSFERS,
    DEFAULT_MAX_TOTAL_HIT,
)
from airsenal.optimization.squad_optimizers import DEFAULT_SQUAD_OPTIMIZER
from airsenal.optimization.transfer_optimizers import DEFAULT_TRANSFER_OPTIMIZER
from airsenal.prediction.minutes_models import DEFAULT_MINUTES_MODEL
from airsenal.prediction.player_models import DEFAULT_PLAYER_MODEL
from airsenal.prediction.points_models import DEFAULT_POINTS_MODEL
from airsenal.prediction.team_models import DEFAULT_TEAM_MODEL


class OptionGroup:
    """Base class for dataclasses where each field is a command-line option."""


@dataclass(frozen=True, kw_only=True)
class PredictionOptions(OptionGroup):
    """The options of every command that predicts points."""

    player_model: options.PlayerModel = DEFAULT_PLAYER_MODEL
    team_model: options.TeamModel = DEFAULT_TEAM_MODEL
    minutes_model: options.MinutesModel = DEFAULT_MINUTES_MODEL
    points_model: options.PointsModel = DEFAULT_POINTS_MODEL
    epsilon: options.Epsilon = None
    bonus: options.Bonus = True
    cards: options.Cards = True
    saves: options.Saves = True
    def_con: options.DefCon = True


@dataclass(frozen=True, kw_only=True)
class TransferOptions(OptionGroup):
    """The options of every command that optimizes transfers."""

    transfer_optimizer: options.TransferOptimizer = DEFAULT_TRANSFER_OPTIMIZER
    squad_optimizer: options.SquadOptimizer = DEFAULT_SQUAD_OPTIMIZER
    num_thread: options.NumThread = None
    num_iterations: options.NumIterations = None
    max_expansions: options.MaxExpansions = None
    num_generations: options.NumGenerations = None
    population_size: options.PopulationSize = None
    num_free_transfers: options.NumFreeTransfers = None
    max_transfers: options.MaxTransfers = DEFAULT_MAX_OPT_TRANSFERS
    max_hit: options.MaxHit = DEFAULT_MAX_TOTAL_HIT
    allow_unused: options.AllowUnused = False
    subs: options.Subs = True
    wildcard_gameweek: options.WildcardGameweek = None
    free_hit_gameweek: options.FreeHitGameweek = None
    triple_captain_gameweek: options.TripleCaptainGameweek = None
    bench_boost_gameweek: options.BenchBoostGameweek = None
    chip_heuristic: options.ChipHeuristic = None
    each_chip_once: options.EachChipOnce = False


def expand_option_groups(command: Callable[..., None]) -> Callable[..., None]:
    """
    Replace each `OptionGroup` parameter of a command with one option for each field.

    Typer only sees the separate options, and the command only sees the groups.
    """
    groups: dict[str, type[OptionGroup]] = {}
    parameters: list[inspect.Parameter] = []
    for parameter in inspect.signature(command).parameters.values():
        group = parameter.annotation
        if inspect.isclass(group) and issubclass(group, OptionGroup):
            groups[parameter.name] = group
            parameters.extend(inspect.signature(group).parameters.values())
        else:
            parameters.append(parameter.replace(kind=inspect.Parameter.KEYWORD_ONLY))

    @wraps(command)
    def with_groups(**kwargs: object) -> None:
        for name, group in groups.items():
            fields = inspect.signature(group).parameters
            kwargs[name] = group(**{f: kwargs.pop(f) for f in fields if f in kwargs})
        command(**kwargs)

    # Typer uses both of these to find a command's options. Creating the signature
    # raises an error if two groups have an option with the same name.
    with_groups.__signature__ = inspect.Signature(parameters)  # ty: ignore[missing-attribute]
    with_groups.__annotations__ = {p.name: p.annotation for p in parameters}
    return with_groups
