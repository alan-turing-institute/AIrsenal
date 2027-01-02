"""
Running a from-scratch squad build.

`build_new_squad` chooses fifteen players and reports what it chose. Not to be
confused with `record_initial_squad_transactions` in `entry.history`, which records
fifteen players the FPL entry was already given.
"""

from airsenal.core.console import console, progress_bar
from airsenal.core.logging import get_logger
from airsenal.game.enums import Chip
from airsenal.optimization.moves import ChipGameweeks
from airsenal.optimization.new_squad_plan import best_new_squad
from airsenal.optimization.persist import (
    fill_initial_suggestion_table,
    fill_initial_transaction_table,
)
from airsenal.optimization.plan import Plan
from airsenal.optimization.protocols import (
    SquadOptimizer,
    SquadRequest,
    progress_total,
)
from airsenal.optimization.squad_optimizers import build_squad_optimizer
from airsenal.optimization.squad_score import SquadScoringConfig
from airsenal.reporting.optimization import (
    GameweekRow,
    print_plan_table,
    print_result_panel,
    print_squad_table,
)
from airsenal.reporting.squad_view import formation_table
from airsenal.squad.squad import Squad

logger = get_logger(__name__)


def build_new_squad(
    tag: str,
    gameweeks: list[int],
    season: str,
    fpl_team_id: int,
    optimizer: SquadOptimizer | None = None,
    scoring: SquadScoringConfig | None = None,
    remove_zero: bool = True,
    is_replay: bool = False,
    chips: ChipGameweeks | None = None,
) -> tuple[Squad, Plan]:
    """
    Pick a new squad, report it and save it as a suggestion.

    Returns the squad, and the plan it was picked for, including any chips.
    """
    if optimizer is None:
        optimizer = build_squad_optimizer()
    scoring = scoring if scoring is not None else SquadScoringConfig()
    chips = chips if chips is not None else ChipGameweeks()
    with progress_bar(transient=True) as progress:
        n_steps = progress_total(optimizer)
        task = progress.add_task("Optimising full squad", total=n_steps)

        n_to_compare = 1

        def set_total(n_squads: int) -> None:
            nonlocal n_to_compare
            n_to_compare = n_squads
            if n_squads > 1:
                logger.info("Picking %s squads to allow for chips", n_squads)
            if n_steps is not None:
                progress.update(task, total=n_squads * n_steps)

        def report_step(best_score: float) -> None:
            description = "Optimising full squad"
            # the scores of squads for different gameweeks can't be compared
            if n_to_compare == 1:
                description += f" (best {best_score:.1f}pts)"
            progress.update(task, advance=1, description=description)

        best_squad, plan = best_new_squad(
            optimizer,
            SquadRequest(
                gameweeks=gameweeks,
                tag=tag,
                season=season,
                scoring=scoring,
                remove_zero=remove_zero,
                progress=report_step,
            ),
            chips,
            on_start=set_total,
        )

    gameweek_start = gameweeks[0]
    print_result_panel(
        gameweeks=gameweeks,
        fpl_team_id=fpl_team_id,
        optimised_score=plan.total_score,
        chips=tuple(str(chip) for chip in plan.chips_played if chip),
    )
    print_plan_table(
        [
            GameweekRow(
                gameweek=outcome.gameweek,
                # every player is new in the first gameweek
                transfers=(
                    str(len(best_squad.players))
                    if outcome.gameweek == gameweek_start
                    else outcome.move.label()
                ),
                chip=str(outcome.chip) if outcome.chip else None,
                points_hit=0,
                predicted_points=outcome.undiscounted_points,
            )
            for outcome in plan.outcomes
        ]
    )
    first_chip = plan.outcomes[0].chip
    print_squad_table(best_squad.players)
    console.print(
        formation_table(
            best_squad,
            tag,
            gameweek_start,
            bench_boost=first_chip is Chip.BENCH_BOOST,
            triple_captain=first_chip is Chip.TRIPLE_CAPTAIN,
        )
    )

    fill_initial_suggestion_table(
        best_squad,
        chip=first_chip,
        gameweek=gameweek_start,
        tag=tag,
        season=season,
        fpl_team_id=fpl_team_id,
    )
    if is_replay:
        # a replay imitates applying the suggestions by recording them as transactions
        fill_initial_transaction_table(
            best_squad,
            gameweek=gameweek_start,
            tag=tag,
            season=season,
            fpl_team_id=fpl_team_id,
        )
    return best_squad, plan
