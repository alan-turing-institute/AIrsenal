"""
Choosing a new squad and when to play each chip.

Chips change which squad is best:

- a bench boost or triple captain counts more of its points in that gameweek
- a wildcard replaces it, so it is only needed for the gameweeks before that
- a free hit replaces it for one gameweek, which it isn't needed for

A squad optimizer picks one squad for a given set of gameweeks. This finds the squads
needed for each way of playing the chips, and keeps the ones with the best total score.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace

from airsenal.core.logging import get_logger
from airsenal.game.chips import allowed_in_first_gameweek, chips_used_up
from airsenal.game.enums import Chip
from airsenal.optimization.chip_timing import heuristic_chip_gameweeks
from airsenal.optimization.moves import ChipGameweeks, ChipSchedule, GameweekMove
from airsenal.optimization.plan import GameweekOutcome, Plan
from airsenal.optimization.protocols import SquadOptimizer, SquadRequest
from airsenal.optimization.squad_score import (
    get_discount_factor,
    get_discounted_squad_score,
)
from airsenal.squad.squad import Squad

logger = get_logger(__name__)

# The chip played in each gameweek, or None.
type ChipPlan = dict[int, Chip | None]


@dataclass(frozen=True)
class SquadPeriod:
    """The gameweeks one squad is used for, and the chips played with it."""

    gameweeks: tuple[int, ...]
    bench_boost_gameweek: int | None = None
    triple_captain_gameweek: int | None = None


def chip_plans(
    gameweeks: list[int], chips: ChipGameweeks, season: str
) -> list[ChipPlan]:
    """
    The ways of playing `chips` to consider with a new squad.

    As in a transfer search, a chip with a set gameweek is always played then, and one
    that can be played in any gameweek is tried in all of them. Each is played at most
    once. Plans that could play another chip as well are left out, because playing it
    never lowers a squad's predicted score.

    A new squad can't be replaced in its first gameweek, so a wildcard or free hit is
    not played then.
    """
    first = gameweeks[0]
    if first in (chips.wildcard, chips.free_hit):
        logger.warning(
            "Not playing a wildcard or free hit in gameweek %s, as the whole squad is "
            "new.",
            first,
        )
        chips = replace(
            chips,
            wildcard=-1 if chips.wildcard == first else chips.wildcard,
            free_hit=-1 if chips.free_hit == first else chips.free_hit,
        )
    schedule = ChipSchedule.from_gameweeks(gameweeks, chips)

    def could_play(plan: ChipPlan, gameweek: int) -> list[Chip]:
        """The optional chips that `plan` hasn't used and could play in `gameweek`."""
        used = chips_used_up(
            (*chips.played, *plan.items()), gameweek, season, once_from=first
        )
        return [
            chip
            for chip in Chip
            if schedule.for_gameweek(gameweek).allows(chip, used)
            and (gameweek != first or allowed_in_first_gameweek(chip))
        ]

    def extend(plan: ChipPlan, remaining: list[int]) -> Iterator[ChipPlan]:
        if not remaining:
            yield plan
            return
        gameweek, *later = remaining
        to_play = schedule.for_gameweek(gameweek).chip_to_play
        options = [to_play] if to_play else [None, *could_play(plan, gameweek)]
        for chip in options:
            yield from extend({**plan, gameweek: chip}, later)

    return [
        plan
        for plan in extend({}, gameweeks)
        if not any(
            chip is None and could_play(plan, gameweek)
            for gameweek, chip in plan.items()
        )
    ]


def squad_periods(plan: ChipPlan) -> list[SquadPeriod]:
    """The squads needed for a chip plan. The first is the new squad."""
    kept: list[list[int]] = [[]]
    free_hits = []
    for gameweek, chip in plan.items():
        if chip is Chip.FREE_HIT:
            free_hits.append([gameweek])
            continue
        if chip is Chip.WILDCARD:
            kept.append([])
        kept[-1].append(gameweek)

    def period(gameweeks: list[int]) -> SquadPeriod:
        played = {plan[gameweek]: gameweek for gameweek in gameweeks}
        return SquadPeriod(
            tuple(gameweeks),
            bench_boost_gameweek=played.get(Chip.BENCH_BOOST),
            triple_captain_gameweek=played.get(Chip.TRIPLE_CAPTAIN),
        )

    return [period(gameweeks) for gameweeks in (*kept, *free_hits)]


def best_new_squad(
    optimizer: SquadOptimizer,
    request: SquadRequest,
    chips: ChipGameweeks,
    on_start: Callable[[int], None] | None = None,
) -> tuple[Squad, Plan]:
    """
    Pick a new squad, and the gameweek to play each chip in.

    The chip heuristic needs a squad to choose gameweeks for, so it is given the best
    one without any chips. The squad is then picked again to suit its choices.

    Args:
        request: For the whole range of gameweeks. Its chip gameweeks are not used.
        on_start: Called with the total number of squads to optimize, whenever it
            changes.

    Returns:
        The squad for the first gameweek, and the plan for every gameweek.
    """
    gameweeks = request.gameweeks
    root_gameweek = gameweeks[0]
    squads: dict[SquadPeriod, Squad] = {}

    def pick_squads(periods: list[SquadPeriod]) -> None:
        """Pick the squads that haven't been already."""
        to_pick = [period for period in periods if period not in squads]
        if on_start is not None and to_pick:
            on_start(len(squads) + len(to_pick))
        for period in to_pick:
            squads[period] = optimizer.optimize(
                replace(
                    request,
                    gameweeks=list(period.gameweeks),
                    root_gameweek=root_gameweek,
                    bench_boost_gameweek=period.bench_boost_gameweek,
                    triple_captain_gameweek=period.triple_captain_gameweek,
                )
            )

    if chips.heuristic:
        without_chips = SquadPeriod(tuple(gameweeks))
        pick_squads([without_chips])
        used = chips_used_up(chips.played, root_gameweek, request.season)
        chips = replace(
            heuristic_chip_gameweeks(
                squads[without_chips],
                set(Chip) - set(used),
                gameweeks,
                request.tag,
                request.season,
                request.dbsession,
                is_new_squad=True,
            ),
            played=chips.played,
        )

    plans = [
        (plan, squad_periods(plan))
        for plan in chip_plans(gameweeks, chips, request.season)
    ]
    # different plans often need some of the same squads
    periods = list(dict.fromkeys(period for _, needed in plans for period in needed))
    pick_squads(periods)
    scores = {
        period: {
            gameweek: get_discounted_squad_score(
                squads[period],
                [gameweek],
                request.tag,
                root_gameweek,
                period.bench_boost_gameweek,
                period.triple_captain_gameweek,
                sub_weights=request.scoring.sub_weights,
            )
            for gameweek in period.gameweeks
        }
        for period in periods
    }

    best, needed = max(
        plans,
        key=lambda candidate: sum(
            sum(scores[period].values()) for period in candidate[1]
        ),
    )
    period_for = {
        gameweek: period for period in needed for gameweek in period.gameweeks
    }
    return squads[needed[0]], Plan(
        root_gameweek=root_gameweek,
        outcomes=_outcomes(best, period_for, squads, scores),
    )


def _outcomes(
    plan: ChipPlan,
    period_for: dict[int, SquadPeriod],
    squads: dict[SquadPeriod, Squad],
    scores: dict[SquadPeriod, dict[int, float]],
) -> tuple[GameweekOutcome, ...]:
    """What happens in each gameweek, not including buying the new squad itself."""
    root_gameweek = next(iter(plan))
    outcomes = []
    kept = squads[period_for[root_gameweek]]
    for gameweek, chip in plan.items():
        period = period_for[gameweek]
        squad = squads[period]
        before = {p.player_id for p in kept.players}
        after = {p.player_id for p in squad.players}
        move = GameweekMove(chip=chip)
        outcomes.append(
            GameweekOutcome(
                gameweek=gameweek,
                move=move,
                points=scores[period][gameweek],
                discount_factor=get_discount_factor(root_gameweek, gameweek),
                points_hit=0,
                free_transfers=0,
                players_in=tuple(sorted(after - before)),
                players_out=tuple(sorted(before - after)),
                bank=squad.budget,
            )
        )
        if move.carry_forward:
            kept = squad
    return tuple(outcomes)
