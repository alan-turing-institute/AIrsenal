"""
The interfaces the optimisation algorithms have to implement.

- `SquadOptimizer` picks a new squad of fifteen players for a gameweek window.
- `TransferStrategy` picks one gameweek's transfers, given a squad, as a `Proposal`.
- `TransferOptimizer` picks a move for every gameweek in a range, as a `Plan`
  (`optimization/plan.py`).

Each only requires one method. See `progress_total` for an optional method that sets
the length of a component's progress bar.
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
DEFAULT_N_ITERATIONS = 100
DEFAULT_MAX_OPT_TRANSFERS = 2
DEFAULT_MAX_TOTAL_HIT = 8


class ProgressUpdater(Protocol):
    """
    Advances one of the optimizer's progress bars by one step.

    Call it with no arguments to add a finished strategy to the overall bar, or with
    a worker index to add a candidate squad to that worker's bar.
    """

    def __call__(self, index: int | None = ...) -> None: ...


# (worker index, strategy label, number of candidate squads) - restarts one worker's
# progress bar for a new strategy. If the number is None (unknown), the bar is
# indeterminate.
type ProgressResetter = Callable[[int, str, int | None], None]

# Called once per candidate squad a strategy considers.
type StepCounter = Callable[[], None]


def _n_increments(component: object, *args: object) -> int | None:
    """What `component.n_increments(*args)` returns, if it has that method."""
    n_increments = getattr(component, "n_increments", None)
    if not callable(n_increments):
        return None
    total = n_increments(*args)
    return int(total) if total is not None else None


def progress_total(optimizer: object, effort: int | None = None) -> int | None:
    """
    How many steps `optimizer` will take, or None if unknown.

    Uses the optional `n_increments` method a component can add to set the length of
    its progress bar. Without it, the progress bar is indeterminate.
    """
    if effort is None:
        return _n_increments(optimizer)
    return _n_increments(optimizer, effort)


@dataclass(frozen=True)
class TransferRequest:
    """Everything a strategy needs to pick this gameweek's transfers."""

    move: GameweekMove
    squad: Squad
    tag: str
    gameweeks: list[int]
    # The first gameweek of the whole search, which is different to `gameweeks[0]` for
    # transfers later in the plan. Points are discounted by how far a gameweek is from
    # the root, and players' prices and clubs are always the ones at the root. Prices
    # in later gameweeks are not known yet or, in a replay, are in the future so the
    # search must not use them.
    root_gameweek: int
    season: str
    n_iterations: int = DEFAULT_N_ITERATIONS
    scoring: SquadScoringConfig = field(default_factory=SquadScoringConfig)
    squad_optimizer: "SquadOptimizer | None" = None
    progress: StepCounter | None = None
    # Candidate players, which can be shared across the whole search because prices and
    # clubs are fixed at `root_gameweek`. If None, they are created for this request
    # only.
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
        """Advance the progress bar by one candidate squad."""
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
    How many candidate squads `strategy` will consider, or None if unknown.

    Like `progress_total`, but a strategy's `n_increments` method takes the same
    request as `propose`, because the number of candidates depends on it. `propose`
    advances the bar once per candidate.
    """
    return _n_increments(strategy, request)


# Called once per step of a whole-squad search (e.g. each generation of the genetic
# algorithm), with the best score so far.
type SquadProgress = Callable[[float], None]


@dataclass(frozen=True)
class SquadRequest:
    """Everything an optimizer needs to pick a whole squad."""

    gameweeks: list[int]
    tag: str
    season: str
    # The gameweek to use prices and clubs from, and to discount points relative to, as
    # for `TransferRequest.root_gameweek`. None means the first of `gameweeks`, for
    # building a new squad. For a wildcard later in a transfer plan, use the plan's
    # root gameweek, so prices are consistent with the rest of the plan.
    root_gameweek: int | None = None
    scoring: SquadScoringConfig = field(default_factory=SquadScoringConfig)
    # The squad being replaced, for a wildcard or free hit. Keeping one of its players
    # uses up their selling price rather than their current price, as they are not sold
    # and bought again. `scoring.budget` must be its sale value. None for a new squad.
    base_squad: Squad | None = None
    bench_boost_gameweek: int | None = None
    triple_captain_gameweek: int | None = None
    remove_zero: bool = True
    # How much to search, in units that depend on the optimizer. None means use the
    # optimizer's own configuration, as when building a new squad. Wildcards and free
    # hits in a transfer search set this to --n-iterations.
    effort: int | None = None
    progress: SquadProgress | None = None
    # Only set this in the parent process. A Session can't be shared between processes,
    # so it must be None in requests made by search workers, and requests must never be
    # put on a queue - see tests/squad/test_pickling.py.
    dbsession: Session | None = None

    def advance_progress(self, best_score: float) -> None:
        """Report one step of the search, if a progress callback is set."""
        if self.progress is not None:
            self.progress(best_score)


class SquadOptimizer(Protocol):
    """One way of picking a whole squad from scratch."""

    def optimize(self, request: SquadRequest) -> Squad:
        """
        The best squad this optimizer can find for the request.

        Only returns the squad and not its score, as some optimizers may not use the
        same scoring as `get_discounted_squad_score`.
        """
        ...


@dataclass(frozen=True, slots=True)
class TransferConstraints:
    """What a transfer search is allowed to consider."""

    # None means no limit, which is not the default.
    max_total_hit: int | None = DEFAULT_MAX_TOTAL_HIT
    allow_unused_transfers: bool = False
    max_opt_transfers: int = DEFAULT_MAX_OPT_TRANSFERS
    max_free_transfers: int = MAX_FREE_TRANSFERS
    # Whether a plan can only play each chip once, even if its gameweeks are in both
    # halves of the season and there is one of the chip for each half.
    each_chip_once: bool = False


@dataclass(frozen=True)
class TransferSearchRequest:
    """Everything a transfer optimizer needs to choose a plan."""

    starting_squad: Squad
    gameweeks: list[int]
    tag: str
    season: str
    chip_schedule: ChipSchedule
    n_free_transfers: int
    constraints: TransferConstraints = field(default_factory=TransferConstraints)
    # How squads are scored, by every strategy used in the search.
    scoring: SquadScoringConfig = field(default_factory=SquadScoringConfig)
    # The optimizer used to pick a new squad for wildcards and free hits. None means
    # the default whole-squad optimizer, which is set in `FullSquadStrategy`.
    squad_optimizer: "SquadOptimizer | None" = None
    # (gameweek, chip) for each chip the entry played before the window, so the search
    # does not play one again in the same half of the season.
    chips_played: tuple[tuple[int, Chip], ...] = ()

    def chips_used_up(self, plan: Plan, gameweek: int) -> tuple[Chip, ...]:
        """The chips that can't be played in `gameweek`, having followed `plan`."""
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
