"""
Running a transfer search: everything around the algorithm itself.

Fetching the starting squad, persisting the suggestions and reporting the result.
"""

import json
from dataclasses import replace
from pathlib import Path

from sqlalchemy.orm import Session

from airsenal.core.console import console
from airsenal.core.copy import fastcopy
from airsenal.core.logging import get_logger
from airsenal.core.lookup import ConfigError
from airsenal.db.queries.gameweeks import next_gameweek
from airsenal.db.queries.players import get_player, get_player_name
from airsenal.db.session import get_session
from airsenal.entry.history import NoSquadError, get_starting_squad
from airsenal.entry.pricing import entry_sell_price
from airsenal.entry.state import active_chip, get_free_transfers
from airsenal.game.chips import chips_used_up
from airsenal.game.enums import Chip
from airsenal.game.mappings import chips_by_api_name
from airsenal.game.season import CURRENT_SEASON
from airsenal.optimization.chip_timing import chip_gameweeks, decide_chips
from airsenal.optimization.moves import ChipGameweeks, ChipSchedule
from airsenal.optimization.persist import fill_suggestion_table, fill_transaction_table
from airsenal.optimization.plan import Plan
from airsenal.optimization.protocols import (
    SquadOptimizer,
    TransferConstraints,
    TransferOptimizer,
    TransferSearchRequest,
    TransferSearchResult,
)
from airsenal.optimization.run_squad import build_new_squad
from airsenal.optimization.squad_score import SquadScoringConfig
from airsenal.optimization.transfer_optimizers import (
    AutoOptimizer,
)
from airsenal.remote.discord import post_webhook
from airsenal.remote.errors import RemoteError
from airsenal.remote.fpl_api import FPLDataFetcher, get_fetcher, require_fpl_team_id
from airsenal.reporting.optimization import (
    GameweekRow,
    TransferRow,
    discord_payload,
    lineup_strings,
    print_plan_table,
    print_result_panel,
    print_transfer_table,
)
from airsenal.reporting.squad_view import formation_table
from airsenal.squad.squad import Squad, SquadError

logger = get_logger(__name__)


def save_plan_dump(plans: list[Plan], directory: Path, tag: str) -> None:
    """Write every plan considered to one JSON file, for debugging."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"plans_{tag}.json"
    with path.open("w") as f:
        json.dump([p.to_dict() for p in plans], f, indent=2)
    logger.info("Wrote %s plans to %s", len(plans), path)


def transfer_rows(
    plan: Plan,
    starting_squad: Squad,
    season: str,
    use_api: bool,
    fetcher: FPLDataFetcher | None = None,
    dbsession: Session | None = None,
) -> list[TransferRow]:
    """
    Replay the plan's transfers to find the price each was made at.

    All prices are from the plan's root gameweek, as these are what the search used:
    see `optimization.protocols.TransferRequest.root_gameweek`.
    """
    dbsession = get_session(dbsession)
    squad = starting_squad
    # The gameweek the prices come from, which can be different to the gameweek each
    # transfer is made in.
    priced_at = plan.root_gameweek
    rows = []
    for outcome in plan.outcomes:
        gameweek = outcome.gameweek
        # Keep a copy of the squad before this gameweek's transfers. After a free hit
        # the squad must be reverted to it, or the next gameweek's transfers would
        # be priced using the wrong squad.
        before = fastcopy(squad)
        priced_out = []
        for pid_out, pid_in in zip(
            outcome.players_out, outcome.players_in, strict=True
        ):
            out_player = squad.get_player_from_id(pid_out)
            sale_price = (
                entry_sell_price(
                    out_player,
                    gameweek=priced_at,
                    season=squad.season,
                    fetcher=fetcher,
                    dbsession=dbsession,
                )
                if use_api
                else squad.get_sell_price_for_player(
                    out_player, gameweek=priced_at, dbsession=dbsession
                )
            )
            removed_ok = squad.remove_player(
                pid_out, price=sale_price, gameweek=priced_at
            )
            if not removed_ok:
                msg = f"Failed to remove {pid_out} from squad"
                raise SquadError(msg)
            priced_out.append((out_player, sale_price, pid_in))

        for out_player, sale_price, pid_in in priced_out:
            in_player = get_player(pid_in, dbsession=dbsession)
            purchase_price = in_player.price(priced_at, season) if in_player else None
            added_ok = squad.add_player(
                pid_in,
                price=purchase_price,
                gameweek=priced_at,
                dbsession=dbsession,
            )
            if not added_ok:
                msg = (
                    f"Could not add player {pid_in} to the squad after removing "
                    f"{out_player}"
                )
                raise SquadError(msg)
            rows.append(
                TransferRow(
                    gameweek=gameweek,
                    player_out=str(out_player),
                    position_out=out_player.position,
                    team_out=out_player.team,
                    sale_price=sale_price,
                    player_in=(
                        str(in_player)
                        if in_player
                        else str(get_player_name(pid_in) or pid_in)
                    ),
                    position_in=in_player.position(season) if in_player else None,
                    team_in=in_player.team(priced_at, season) if in_player else None,
                    purchase_price=purchase_price,
                )
            )
        if not outcome.move.carry_forward:
            squad = before
    return rows


def plan_rows(plan: Plan) -> list[GameweekRow]:
    """The plan's moves in each gameweek, as rows for the summary table."""
    return [
        GameweekRow(
            gameweek=outcome.gameweek,
            transfers=outcome.move.label(),
            chip=str(outcome.chip) if outcome.chip else None,
            points_hit=outcome.points_hit,
            predicted_points=outcome.undiscounted_points,
        )
        for outcome in plan.outcomes
    ]


def squad_for_next_gameweek(
    plan: Plan,
    season: str = CURRENT_SEASON,
    fpl_team_id: int | None = None,
    use_api: bool = False,
) -> Squad:
    """The squad after making the transfers in the plan's first gameweek."""
    outcome = plan.outcomes[0]
    gameweek = outcome.gameweek
    squad = get_starting_squad(
        gameweek=gameweek,
        season=season,
        fpl_team_id=fpl_team_id,
        use_api=use_api,
    )
    for pid_out in outcome.players_out:
        price = (
            entry_sell_price(
                squad.get_player_from_id(pid_out), gameweek=gameweek, season=season
            )
            if use_api
            else None
        )
        if not squad.remove_player(pid_out, price=price, gameweek=gameweek):
            msg = f"Player {pid_out} is not in the squad"
            raise SquadError(msg)
    for pid_in in outcome.players_in:
        if not squad.add_player(pid_in, gameweek=gameweek):
            msg = f"Could not add player {pid_in} to squad"
            raise SquadError(msg)

    return squad


def available_chips(
    chips: ChipGameweeks,
    gameweek: int,
    season: str = CURRENT_SEASON,
    fpl_team_id: int | None = None,
    fetcher: FPLDataFetcher | None = None,
) -> frozenset[Chip]:
    """
    The chips the entry has left to play in `gameweek`.

    If given a fetcher this comes from the API. Without a login it is worked out from
    the chips in the entry's public history, or if that fails too then no chips are
    available. Without a fetcher (e.g. in a replay) `chips.played` is used instead.
    """
    if fetcher is None:
        return frozenset(Chip) - set(chips_used_up(chips.played, gameweek, season))
    try:
        names = fetcher.get_available_chips(fpl_team_id)
    except RemoteError:
        logger.warning(
            "Failed to get available chips from a logged in API. Will work them out "
            "from the chips played in past gameweeks."
        )
        return _chips_left_from_history(gameweek, season, fpl_team_id, fetcher)
    unknown = sorted(set(names) - set(chips_by_api_name))
    if unknown:
        logger.warning("Ignoring chips AIrsenal does not know: %s", unknown)
    return frozenset(
        chips_by_api_name[name] for name in names if name in chips_by_api_name
    )


def _chips_left_from_history(
    gameweek: int, season: str, fpl_team_id: int | None, fetcher: FPLDataFetcher
) -> frozenset[Chip]:
    """The chips not yet played in the entry's history, which doesn't need a login."""
    try:
        history = fetcher.get_fpl_team_history_data(fpl_team_id)
    except RemoteError:
        logger.warning("Failed to get the chips already played, so won't play any.")
        return frozenset()
    played = [
        (chip["event"], chips_by_api_name.get(chip["name"]))
        for chip in history.get("chips", [])
    ]
    return frozenset(Chip) - set(chips_used_up(played, gameweek, season))


def _already_active_chip(
    gameweek: int, fpl_team_id: int | None, fetcher: FPLDataFetcher | None
) -> Chip | None:
    """The chip the entry has activated for `gameweek`, if that is the next one."""
    if fetcher is None or gameweek != next_gameweek():
        return None
    try:
        return active_chip(fetcher.get_chips(fpl_team_id))
    except RemoteError:
        return None


def _chips_by_heuristic(
    chips: ChipGameweeks,
    squad: Squad,
    gameweeks: list[int],
    tag: str,
    season: str = CURRENT_SEASON,
    fpl_team_id: int | None = None,
    fetcher: FPLDataFetcher | None = None,
) -> ChipGameweeks:
    """Choose chip gameweeks with `chip_timing`, keeping the record of chips played."""
    available = available_chips(
        chips, gameweeks[0], season=season, fpl_team_id=fpl_team_id, fetcher=fetcher
    )
    active = _already_active_chip(gameweeks[0], fpl_team_id, fetcher)
    decisions = decide_chips(
        squad, available, gameweeks, tag, season=season, active=active
    )
    for gameweek, chip, why in decisions:
        if chip is not None:
            logger.info("Chip heuristic: %s in gameweek %s - %s", chip, gameweek, why)
    return replace(chip_gameweeks(decisions), played=chips.played, heuristic=True)


def _load_starting_squad(
    gameweek: int,
    season: str,
    fpl_team_id: int,
    fetcher: FPLDataFetcher,
    *,
    use_api: bool,
) -> Squad | None:
    """
    The squad to make transfers from, or None if the entry has not picked one yet.

    Raises:
        ConfigError: The entry should have a squad, but it could not be loaded.
    """
    try:
        return get_starting_squad(
            gameweek=gameweek,
            season=season,
            fpl_team_id=fpl_team_id,
            use_api=use_api,
            fetcher=fetcher,
        )
    except NoSquadError as e:
        if use_api and gameweek > 1:
            # The entry's squad could not be loaded, which doesn't mean it has none.
            # A new squad would suggest replacing every player.
            msg = (
                f"Could not get the current squad of FPL team {fpl_team_id} from "
                "the API or the database. Check your login details and run "
                "`airsenal db update`, or use `airsenal optimize squad` if the "
                "team has not played a gameweek yet."
            )
            raise ConfigError(msg) from e
        logger.warning(
            "No existing squad or transfers found for team_id %s", fpl_team_id
        )
        return None


def _save_result(
    result: TransferSearchResult,
    starting_squad: Squad,
    tag: str,
    season: str,
    fpl_team_id: int,
    *,
    save_plans: Path | None,
    is_replay: bool,
) -> None:
    """
    Write the best plan to the database, and every plan to `save_plans` if given.

    A replay also records the transfers as transactions, to imitate applying them.
    """
    if save_plans is not None:
        save_plan_dump(list(result.considered), save_plans, tag)
    fill_suggestion_table(result.baseline_score, result.best, season, fpl_team_id)
    if is_replay:
        fill_transaction_table(
            starting_squad,
            result.best,
            tag=tag,
            season=season,
            fpl_team_id=fpl_team_id,
        )


def _print_result(
    result: TransferSearchResult,
    plan: list[GameweekRow],
    transfers: list[TransferRow],
    fpl_team_id: int,
) -> None:
    """Print the best plan's score, and what it does in each gameweek."""
    best_plan = result.best
    console.print()
    print_result_panel(
        gameweeks=list(best_plan.gameweeks),
        fpl_team_id=fpl_team_id,
        optimised_score=best_plan.total_score,
        baseline_score=result.baseline_score,
        points_hit=best_plan.total_points_hit,
        chips=tuple(str(c) for c in best_plan.chips_played if c),
    )
    print_plan_table(plan)
    print_transfer_table(transfers)


def run_optimization(
    gameweeks: list[int],
    tag: str,
    season: str = CURRENT_SEASON,
    fpl_team_id: int | None = None,
    chips: ChipGameweeks | None = None,
    num_free_transfers: int | None = None,
    constraints: TransferConstraints | None = None,
    optimizer: TransferOptimizer | None = None,
    squad_optimizer: SquadOptimizer | None = None,
    scoring: SquadScoringConfig | None = None,
    save_plans: Path | None = None,
    is_replay: bool = False,
) -> tuple[Squad, Plan | None]:
    """
    Search every move-and-gameweek combination for the best whole-window plan.

    Each chip gameweek is -1 not to play that chip at all, 0 to let the search
    choose the gameweek, or the gameweek to play it in.
    `chips.played` are the chips already spent before `gameweeks`.
    """
    if chips is None:
        chips = ChipGameweeks()
    if constraints is None:
        constraints = TransferConstraints()
    if optimizer is None:
        optimizer = AutoOptimizer()
    if scoring is None:
        scoring = SquadScoringConfig()
    fpl_team_id = require_fpl_team_id(fpl_team_id)
    fetcher = get_fetcher(fpl_team_id)

    use_api = season == CURRENT_SEASON and not is_replay

    with console.status("Optimising transfers..."):
        logger.info("Running optimization with fpl_team_id %s", fpl_team_id)
        starting_squad = _load_starting_squad(
            gameweeks[0], season, fpl_team_id, fetcher, use_api=use_api
        )
        if starting_squad is None:
            logger.info("Will suggest a new starting squad:")
            new_squad = build_new_squad(
                tag=tag,
                gameweeks=gameweeks,
                season=season,
                fpl_team_id=fpl_team_id,
                optimizer=squad_optimizer,
                scoring=scoring,
                is_replay=is_replay,
                chips=chips,
            )
            return new_squad, None

        if num_free_transfers is None:
            num_free_transfers = get_free_transfers(
                gameweeks[0],
                fpl_team_id=fpl_team_id,
                season=season,
                fetcher=fetcher,
                is_replay=is_replay,
            )
        logger.info("Starting with %s free transfers", num_free_transfers)

        if chips.heuristic:
            chips = _chips_by_heuristic(
                chips,
                starting_squad,
                gameweeks,
                tag,
                season=season,
                fpl_team_id=fpl_team_id,
                fetcher=fetcher if use_api else None,
            )

        result = optimizer.search(
            TransferSearchRequest(
                starting_squad=starting_squad,
                gameweeks=gameweeks,
                tag=tag,
                season=season,
                chip_schedule=ChipSchedule.from_gameweeks(gameweeks, chips),
                num_free_transfers=num_free_transfers,
                constraints=constraints,
                scoring=scoring,
                squad_optimizer=squad_optimizer,
                chips_played=chips.played,
            )
        )
        if result.baseline is None:
            logger.warning("No baseline plan was evaluated")
        _save_result(
            result,
            starting_squad,
            tag,
            season,
            fpl_team_id,
            save_plans=save_plans,
            is_replay=is_replay,
        )

    best_plan = result.best
    plan = plan_rows(best_plan)
    transfers = transfer_rows(
        best_plan,
        fastcopy(starting_squad),
        season,
        use_api=use_api,
        fetcher=fetcher,
    )
    _print_result(result, plan, transfers, fpl_team_id)

    best_squad = squad_for_next_gameweek(
        best_plan, season=season, fpl_team_id=fpl_team_id, use_api=use_api
    )
    first_outcome = best_plan.outcomes[0]
    console.print(
        formation_table(
            best_squad,
            tag,
            first_outcome.gameweek,
            bench_boost=first_outcome.chip is Chip.BENCH_BOOST,
            triple_captain=first_outcome.chip is Chip.TRIPLE_CAPTAIN,
        )
    )

    if not is_replay:
        lineup = lineup_strings(
            best_squad, best_plan.total_score, result.baseline_score, fpl_team_id
        )
        post_webhook(discord_payload(plan, transfers, lineup))

    return best_squad, best_plan
