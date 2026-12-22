"""Posting AIrsenal's recommended starting eleven, captain and bench order to FPL."""

from typing import Any

from airsenal.apply.chips import (
    LINEUP_CHIPS,
    ChipUnavailableError,
    chip_label,
    chip_to_send,
    suggested_chip,
)
from airsenal.core.console import confirm, console
from airsenal.core.logging import get_logger
from airsenal.core.lookup import ConfigError
from airsenal.db.queries.gameweeks import next_gameweek
from airsenal.db.queries.players import (
    require_api_id,
    require_player,
    require_player_from_api_id,
)
from airsenal.db.queries.tags import check_tag_valid, get_latest_prediction_tag
from airsenal.entry.state import active_chip
from airsenal.game.enums import Chip, Position
from airsenal.game.mappings import api_names_by_chip
from airsenal.remote.fpl_api import get_fetcher
from airsenal.reporting.squad_view import formation_table
from airsenal.squad.player import SquadPlayer, bench_position
from airsenal.squad.squad import Squad

logger = get_logger(__name__)


def print_lineup(squad: Squad, chip: Chip | None, tag: str, gameweek: int) -> None:
    console.print(
        formation_table(
            squad,
            tag,
            gameweek,
            bench_boost=chip == Chip.BENCH_BOOST,
            triple_captain=chip == Chip.TRIPLE_CAPTAIN,
        )
    )


def confirm_lineup(
    squad: Squad, tag: str, gameweek: int, *, chip: Chip | None = None
) -> bool:
    """Show the lineup and ask before posting it."""
    print_lineup(squad, chip, tag, gameweek)
    if not confirm("Apply changes to lineup?", default=False):
        return False
    logger.info("Applying Changes...")
    return True


def build_lineup_payload(squad: Squad, chip: Chip | None = None) -> dict[str, Any]:
    """The body of a lineup request. With no `chip`, cancels any that is active."""

    def to_dict(player: SquadPlayer, pos_int: int) -> dict[str, Any]:
        return {
            "element": require_api_id(require_player(player.player_id)),
            "position": pos_int,
            "is_captain": player.is_captain,
            "is_vice_captain": player.is_vice_captain,
        }

    # the starting eleven, goalkeeper first and forwards last
    lineup = sorted(
        (p for p in squad.players if p.is_starting),
        key=lambda p: Position.back_to_front().index(Position(p.position)),
    )
    picks = [to_dict(p, i) for i, p in enumerate(lineup, start=1)]

    sub_gk = next(
        p for p in squad.players if not p.is_starting and p.position == Position.GKP
    )
    picks.append(to_dict(sub_gk, 12))

    available_sub_positions = list(range(4))
    available_sub_positions.remove(bench_position(sub_gk))
    subs_outfield = [
        p for p in squad.players if not p.is_starting and p.position != Position.GKP
    ]
    for s in subs_outfield:
        picks.append(to_dict(s, 13 + available_sub_positions.index(bench_position(s))))

    return {"chip": api_names_by_chip[chip] if chip else None, "picks": picks}


def lineup_chip(
    entry_chips: list[dict[str, Any]], gameweek: int, fpl_team_id: int | None = None
) -> Chip | None:
    """
    The bench boost or triple captain to send with the lineup, if any.

    The lineup can still be set if the suggested chip can't be played, so that is only
    a warning.
    """
    suggested = suggested_chip(gameweek, fpl_team_id)
    try:
        return chip_to_send(suggested, LINEUP_CHIPS, entry_chips)
    except ChipUnavailableError as error:
        logger.warning("%s Setting the lineup without it.", error)
        return chip_to_send(None, LINEUP_CHIPS, entry_chips)


def get_lineup_from_payload(lineup: dict[str, Any]) -> Squad:
    """
    Build a Squad from a `get_lineup` response - the inverse of `build_lineup_payload`.

    `lineup["picks"]` holds one dict per player, of the form
    `{"element": 353, "position": 1, "selling_price": 55, "multiplier": 1,
    "purchase_price": 55, "is_captain": false, "is_vice_captain": false}`.
    """
    s = Squad()
    for p in lineup["picks"]:
        # An existing squad can have more than three players from one club, if a player
        # has moved there since they were bought.
        s.add_player(
            require_player_from_api_id(p["element"]),
            check_budget=False,
            check_team=False,
        )

    if s.is_complete():
        return s
    msg = "Squad incomplete"
    raise RuntimeError(msg)


def set_lineup(
    fpl_team_id: int | None = None,
    skip_check: bool = False,
    dry_run: bool = False,
) -> None:
    """
    Choose the best lineup and captain using the latest predictions, and post them.

    Also plays a bench boost or triple captain, if the latest optimization run suggests
    one for the next gameweek. If one is already active it is kept.

    Args:
        skip_check: Post without asking. Ignored under `dry_run`.
        dry_run: Show the payload without posting it.

    Raises:
        ConfigError: The latest predictions don't include the next gameweek, so every
            player would be predicted to score zero.
    """
    gameweek = next_gameweek()
    tag = get_latest_prediction_tag()
    if not check_tag_valid(tag, [gameweek]):
        msg = (
            f"The latest predictions don't include gameweek {gameweek}, so can't be "
            "used to choose a lineup. Run `airsenal predict` first."
        )
        raise ConfigError(msg)

    fetcher = get_fetcher(fpl_team_id)
    logger.info("fpl_team_id is %s", fetcher.FPL_TEAM_ID)
    picks = fetcher.get_lineup()
    logger.debug("Got picks %s", picks)
    squad = get_lineup_from_payload(picks)
    logger.debug("got squad: %s", squad)

    squad.optimize_lineup(tag, gameweek)

    active = active_chip(picks["chips"])
    chip = lineup_chip(picks["chips"], gameweek, fetcher.FPL_TEAM_ID)
    if chip is not None and chip == active:
        logger.info("Keeping your active %s", chip_label(chip))

    if dry_run:
        print_lineup(squad, chip, tag, gameweek)
        console.print("[bold]Dry run: this is what would be posted[/bold]")
        console.print(build_lineup_payload(squad, chip))
        return

    if not skip_check:
        if not confirm_lineup(squad, tag, gameweek, chip=chip):
            logger.info("Not proceeding with lineup update")
            return
        if (
            chip is not None
            and chip != active
            and not confirm(f"Also play your {chip_label(chip)} chip?", default=False)
        ):
            logger.info("Setting the lineup without your %s", chip_label(chip))
            chip = None

    fetcher.post_lineup(build_lineup_payload(squad, chip))
