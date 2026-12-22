"""
The contracts the optimisation algorithms have to satisfy.

- `SquadOptimizer` picks fifteen players from nothing, for one gameweek window.
- `TransferStrategy` picks one gameweek's move, starting from a squad.
- `TransferOptimizer` picks a move for every gameweek in a range.

Each declares only the method that does the work; see `progress_total` for the
optional method a component can add to size its own progress bar.

What they produce: a `Proposal` (below) for one gameweek, a `Plan`
(`optimization/plan.py`) for a whole window.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from sqlalchemy.orm.session import Session

from airsenal.game.chips import chips_used_up
from airsenal.game.enums import Chip
from airsenal.game.scoring import MAX_FREE_TRANSFERS
from airsenal.optimization.moves import ChipSchedule, GameweekMove
from airsenal.optimization.plan import Plan, TransferSearchResult
from airsenal.optimization.squad_score import SquadScoringConfig
from airsenal.squad.player import CandidateCache
from airsenal.squad.squad import Squad

# Defaults for `TransferRequest` and `TransferConstraints` below, and for the tree
# search's own signatures.
DEFAULT_NUM_ITERATIONS = 100
DEFAULT_MAX_OPT_TRANSFERS = 2
DEFAULT_MAX_TOTAL_HIT = 8


class ProgressUpdater(Protocol):
    """
    Counts off one step of the optimizer's progress display.

    Called with no arguments for a finished strategy on the overall bar, or with
    a worker index for one candidate squad on that worker's own bar.
    """

    def __call__(self, index: int | None = ...) -> None: ...


# (worker index, strategy label, candidate squads to consider) - restarts one
# worker's bar for a new strategy. None candidates means the strategy could not
# say, and that worker's bar runs indeterminate.
type ProgressResetter = Callable[[int, str, int | None], None]

# Called once per candidate squad a strategy considers.
type StepCounter = Callable[[], None]


def _num_increments(component: object, *args: object) -> int | None:
    """What `component.num_increments(*args)` returns, if it has that method."""
    num_increments = getattr(component, "num_increments", None)
    if not callable(num_increments):
        return None
    total = num_increments(*args)
    return int(total) if total is not None else None


def progress_total(optimizer: object, effort: int | None = None) -> int | None:
    """
    How many steps `optimizer` will take, if it is able to say.

    Uses the optional `num_increments` method a component can add to size its own
    progress bar. If a component has no way of knowing how many steps it will take,
    the bar runs indeterminate.
    """
    if effort is None:
        return _num_increments(optimizer)
    return _num_increments(optimizer, effort)


@dataclass(frozen=True)
class TransferRequest:
    """Everything a strategy needs to pick this gameweek's transfers."""

    move: GameweekMove
    squad: Squad
    tag: str
    gameweeks: list[int]
    # The first gameweek of the whole search, which is not `gameweeks[0]` once the
    # tree is more than one gameweek deep. Two things hang off it: how far ahead a
    # gameweek is, and so how much its points are discounted; and the gameweek
    # every price and club is read as at. Prices are fixed at the root because the
    # later ones are not known - for the season being played they do not exist
    # yet, and in a replay they are the future, which the search must not see.
    root_gameweek: int
    season: str
    num_iterations: int = DEFAULT_NUM_ITERATIONS
    scoring: SquadScoringConfig = field(default_factory=SquadScoringConfig)
    squad_optimizer: "SquadOptimizer | None" = None
    progress: StepCounter | None = None
    # Candidate players built once for the whole search, which can share them
    # because every price and club is read as at `root_gameweek`. None builds
    # them afresh for this request alone.
    candidates: CandidateCache | None = None

    @property
    def chip(self) -> Chip | None:
        return self.move.chip

    @property
    def transfer_gameweek(self) -> int:
        """The gameweek the transfers are made for."""
        return self.gameweeks[0]

    @property
    def bench_boost_gameweek(self) -> int | None:
        """The gameweek to score with a boosted bench, if any."""
        return self.transfer_gameweek if self.chip is Chip.BENCH_BOOST else None

    @property
    def triple_captain_gameweek(self) -> int | None:
        """The gameweek to score with a tripled captain, if any."""
        return self.transfer_gameweek if self.chip is Chip.TRIPLE_CAPTAIN else None

    def advance_progress(self) -> None:
        """Count off one of the candidate squads this strategy considers."""
        if self.progress is not None:
            self.progress()


@dataclass(frozen=True)
class Proposal:
    """What a strategy decided to do for one gameweek."""

    squad: Squad
    players_in: list[int]
    players_out: list[int]


class TransferStrategy(Protocol):
    """One way of choosing a gameweek's transfers."""

    def propose(self, request: TransferRequest) -> Proposal: ...


def strategy_total(strategy: TransferStrategy, request: TransferRequest) -> int | None:
    """
    How many candidate squads `strategy` will consider, if it is able to say.

    As `progress_total`, but a strategy's cost depends on what it is being asked,
    so its `num_increments` takes the same request `propose` does. `propose`
    advances the bar once per candidate.
    """
    return _num_increments(strategy, request)


# Called once per step of a whole-squad search, with the best score so far. What a
# step is depends on the optimizer - a generation, for the genetic algorithm.
type SquadProgress = Callable[[float], None]


@dataclass(frozen=True)
class SquadRequest:
    """Everything an optimizer needs to pick a whole squad."""

    gameweeks: list[int]
    tag: str
    season: str
    # As `TransferRequest.root_gameweek`: the gameweek every price and club is read
    # as at, and the origin the discount decays from. None means the first gameweek
    # of `gameweeks`, which is what a standalone squad build wants; a wildcard
    # played in the third gameweek of a plan passes the plan's root instead, and so
    # buys at the prices the rest of that search is working from.
    root_gameweek: int | None = None
    scoring: SquadScoringConfig = field(default_factory=SquadScoringConfig)
    bench_boost_gameweek: int | None = None
    triple_captain_gameweek: int | None = None
    remove_zero: bool = True
    # How hard to search, in whatever unit the optimizer sizes itself by. None
    # means "use your own configuration", which is what a standalone squad build
    # wants; the wildcard and free-hit rebuilds inside a transfer search have one
    # --num-iterations knob and pass it here.
    effort: int | None = None
    progress: SquadProgress | None = None
    # Only ever set by a caller in the parent process. A Session cannot cross a
    # process boundary, so a request built inside a search worker leaves this None
    # and a request must never be put on a queue - see tests/squad/test_pickling.py.
    dbsession: Session | None = None

    def advance_progress(self, best_score: float) -> None:
        """Report one step of the search, if anything is watching."""
        if self.progress is not None:
            self.progress(best_score)


class SquadOptimizer(Protocol):
    """One way of picking a whole squad from scratch."""

    def optimize(self, request: SquadRequest) -> Squad:
        """
        The best squad this optimizer can find for the request.

        Returns the squad alone, since not every kind of optimizer can report a
        score in `get_discounted_squad_score` units.
        """
        ...


@dataclass(frozen=True, slots=True)
class TransferConstraints:
    """What a transfer search is allowed to consider."""

    # None is no cap at all, which a search has to be asked for explicitly.
    max_total_hit: int | None = DEFAULT_MAX_TOTAL_HIT
    allow_unused_transfers: bool = False
    max_opt_transfers: int = DEFAULT_MAX_OPT_TRANSFERS
    max_free_transfers: int = MAX_FREE_TRANSFERS
    # Whether a plan can only play each chip once, even if its gameweeks are in both
    # halves of the season and there is one of the chip for each half.
    each_chip_once: bool = False


@dataclass(frozen=True)
class TransferSearchRequest:
    """The problem a transfer optimizer is asked to solve."""

    starting_squad: Squad
    gameweeks: list[int]
    tag: str
    season: str
    chip_schedule: ChipSchedule
    num_free_transfers: int
    constraints: TransferConstraints = field(default_factory=TransferConstraints)
    # How a squad is scored, handed on to every strategy the search runs.
    scoring: SquadScoringConfig = field(default_factory=SquadScoringConfig)
    # A chip that rebuilds the squad delegates to this, so any optimizer that
    # handles wildcards and free hits needs one. None means the default whole-squad
    # optimizer; `FullSquadStrategy` is the single place that resolves it.
    squad_optimizer: "SquadOptimizer | None" = None
    # (gameweek, chip) for each chip the entry played before the window, so a
    # search does not offer one again in the half of the season it belonged to.
    chips_played: tuple[tuple[int, Chip], ...] = ()

    def chips_used_up(self, plan: Plan, gameweek: int) -> tuple[Chip, ...]:
        """The chips with nothing left to play in `gameweek`, after `plan`."""
        return chips_used_up(
            (*self.chips_played, *plan.chips_by_gameweek),
            gameweek,
            self.season,
            once_from=self.gameweeks[0] if self.constraints.each_chip_once else None,
        )


class TransferOptimizer(Protocol):
    """One way of choosing what to do across a range of gameweeks."""

    def search(self, request: TransferSearchRequest) -> TransferSearchResult:
        """The best plan this optimizer can find."""
        ...
