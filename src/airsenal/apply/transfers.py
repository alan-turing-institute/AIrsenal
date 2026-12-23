"""
Applying the recommended transfers from the transfer suggestion table.

Ref:
https://github.com/sk82jack/PSFPL/blob/master/PSFPL/Public/Invoke-FplTransfer.ps1
https://www.reddit.com/r/FantasyPL/comments/b4d6gv/fantasy_api_for_transfers/
https://fpl.readthedocs.io/en/latest/_modules/fpl/models/user.html#User.transfer
"""

from typing import Any, NamedTuple

from airsenal.apply.chips import TRANSFER_CHIPS, chip_label, chip_to_send
from airsenal.core.console import confirm, console, table
from airsenal.core.logging import get_logger
from airsenal.core.lookup import ConfigError
from airsenal.db.queries.gameweeks import next_gameweek
from airsenal.db.queries.players import (
    get_player_from_api_id,
    require_api_id,
    require_player,
    require_player_from_api_id,
)
from airsenal.db.queries.predictions import (
    get_latest_optimization_run,
    get_transfer_suggestions,
)
from airsenal.db.session import get_session
from airsenal.entry.history import get_starting_squad
from airsenal.entry.pricing import entry_sell_price
from airsenal.entry.state import get_bank, get_entry_start_gameweek
from airsenal.game.enums import Chip
from airsenal.game.mappings import api_names_by_chip
from airsenal.game.season import CURRENT_SEASON
from airsenal.remote.errors import RemoteError
from airsenal.remote.fpl_api import FPLDataFetcher, get_fetcher
from airsenal.squad.squad import Squad

logger = get_logger(__name__)


def confirm_transfers(
    num_transfers: int = 0, chip: Chip | None = None, is_new_squad: bool = False
) -> bool:
    """
    Ask before posting transfers to the real FPL entry.

    Asks a second time if they would play a chip, or are likely to cost a points hit.
    """
    if not confirm("Apply transfers? There is no turning back!", default=False):
        return False
    if chip is not None:
        if not confirm(
            f"This will also play your {chip_label(chip)} chip. Proceed?",
            default=False,
        ):
            return False
    elif (
        num_transfers > 2
        and not is_new_squad
        and not confirm(
            "No wildcard or free hit will be played, so these transfers may cost a "
            "points hit. Proceed?",
            default=False,
        )
    ):
        return False
    console.print("Applying Transfers...")
    return True


def bank_after_transfers(pre_bank: int, priced_transfers: list[dict[str, int]]) -> int:
    """Money left in the bank after making the transfers."""
    gain = [
        transfer["selling_price"] - transfer["purchase_price"]
        for transfer in priced_transfers
    ]
    return pre_bank + sum(gain)


def print_output(
    team_id: int,
    gameweek: int,
    priced_transfers: list[dict[str, int]],
    pre_bank: int | None = None,
    post_bank: int | None = None,
) -> None:
    console.print()
    header = f"Transfers to apply for fpl_team_id: {team_id} for gameweek: {gameweek}"
    line = "=" * len(header)
    console.print(f"{header}\n{line}")

    if pre_bank is not None:
        console.print(f"Bank Balance Before transfers is: £{pre_bank / 10}")

    transfer_table = table("Status", "Name", "Price")
    for transfer in priced_transfers:
        transfer_table.add_row(
            "OUT",
            str(get_player_from_api_id(transfer["element_out"])),
            f"£{transfer['selling_price'] / 10}",
        )
        transfer_table.add_row(
            "IN",
            str(get_player_from_api_id(transfer["element_in"])),
            f"£{transfer['purchase_price'] / 10}",
        )

    console.print(transfer_table)

    if post_bank is not None:
        console.print(f"Bank Balance After transfers is: £{post_bank / 10}")
    console.print()


def _entry_squad(team_id: int, season: str, fetcher: FPLDataFetcher) -> Squad:
    """The entry's squad going into the next gameweek."""
    return get_starting_squad(
        gameweek=next_gameweek(),
        season=season,
        fpl_team_id=team_id,
        fetcher=fetcher,
    )


def get_sell_price(
    team_id: int,
    player_id: int,
    season: str = CURRENT_SEASON,
    fetcher: FPLDataFetcher | None = None,
    *,
    squad: Squad | None = None,
) -> int:
    """
    The price this entry can sell a player for, from the FPL API.

    This is needed to post transfers. If it is not available from the API it is
    estimated from the transactions table, which is only correct if the database is up
    to date with the entry's transfers.

    Args:
        squad: The entry's squad, if the caller already has it.
    """
    fetcher = fetcher if fetcher is not None else get_fetcher(team_id)
    if squad is None:
        squad = _entry_squad(team_id, season, fetcher)
    for p in squad.players:
        if p.player_id == player_id:
            return entry_sell_price(p, season=squad.season, fetcher=fetcher)

    msg = f"Player {player_id} not found in FPL team {team_id}"
    raise ValueError(msg)


class SuggestedTransfers(NamedTuple):
    """The suggested transfers for one gameweek from the latest optimization run."""

    players_out: list[int]
    players_in: list[int]
    fpl_team_id: int
    gameweek: int
    chip_played: Chip | None
    is_new_squad: bool


def get_suggested_transfers(
    fpl_team_id: int | None = None,
) -> SuggestedTransfers | None:
    """
    The suggested transfers for the next gameweek, or None if there aren't any.

    Without an `fpl_team_id`, uses the latest suggestions for any entry.
    """
    gameweek = next_gameweek()
    dbsession = get_session()
    run = get_latest_optimization_run(CURRENT_SEASON, fpl_team_id, dbsession=dbsession)
    if run is None:
        logger.warning(
            "No optimization run found for the %s season, FPL team id %s. Run "
            "`airsenal optimize transfers` first.",
            CURRENT_SEASON,
            fpl_team_id,
        )
        return None
    fpl_team_id = run.fpl_team_id

    rows = get_transfer_suggestions(
        gameweek=gameweek,
        season=CURRENT_SEASON,
        fpl_team_id=fpl_team_id,
        dbsession=dbsession,
    )
    if not rows:
        logger.warning(
            "The latest optimization run, at %s, suggests no transfers in gameweek %s "
            "for FPL team id %s",
            run.timestamp,
            gameweek,
            fpl_team_id,
        )
        return None

    chip = Chip(rows[0].chip_played) if rows[0].chip_played else None
    players_out, players_in = [], []

    for row in rows:
        if row.in_or_out < 0:
            players_out.append(row.player_id)
        else:
            players_in.append(row.player_id)
    return SuggestedTransfers(
        players_out, players_in, fpl_team_id, gameweek, chip, run.is_new_squad
    )


def price_transfers(
    players_out: list[int], players_in: list[int], fetcher: FPLDataFetcher
) -> list[dict[str, int]]:
    """
    Pair each player out with a player in, and add the prices needed by the API.

    A player's selling price can be lower than their current price, as FPL only gives
    you half of any rise since you bought them.
    """
    if fetcher.FPL_TEAM_ID is None:
        msg = "FPL team ID not set. Cannot price transfers."
        raise RuntimeError(msg)
    now_cost = fetcher.get_player_summary_data()
    squad = _entry_squad(fetcher.FPL_TEAM_ID, CURRENT_SEASON, fetcher)
    priced_transfers = []
    for player_id_out, player_id_in in zip(players_out, players_in, strict=True):
        api_id_in = require_api_id(require_player(player_id_in))
        priced_transfers.append(
            {
                "element_out": require_api_id(require_player(player_id_out)),
                "selling_price": get_sell_price(
                    fetcher.FPL_TEAM_ID, player_id_out, fetcher=fetcher, squad=squad
                ),
                "element_in": api_id_in,
                "purchase_price": int(now_cost[api_id_in]["now_cost"]),
            }
        )
    return priced_transfers


def separate_transfers_in_or_out(
    transfer_list: list[dict[str, int]],
) -> tuple[list[dict[str, int]], list[dict[str, int]]]:
    """
    Split `price_transfers` output into the transfers out and the transfers in.

    Each input dict has "element_in", "purchase_price", "element_out" and
    "selling_price", which are split into separate dicts for the players in and out.
    """
    transfers_out = [
        {"element_out": t["element_out"], "selling_price": t["selling_price"]}
        for t in transfer_list
    ]
    transfers_in = [
        {"element_in": t["element_in"], "purchase_price": t["purchase_price"]}
        for t in transfer_list
    ]
    return transfers_out, transfers_in


def _position_of(api_id: int) -> str:
    """A player's position, from their FPL API id (not their database id)."""
    player = require_player_from_api_id(api_id)
    position = player.position(CURRENT_SEASON)
    if position is None:
        msg = f"Player {player} has no position for season {CURRENT_SEASON}"
        raise ValueError(msg)
    return position


def pair_by_position(
    transfers_out: list[dict[str, int]], transfers_in: list[dict[str, int]]
) -> list[dict[str, int]]:
    """
    Pair each player out with a player in who plays in the same position.

    The transfer API requires the two players in each transfer to have the same
    position. Sorting both lists by position (alphabetically: DEF, FWD, GKP, MID) makes
    them match.
    """
    return [
        {**out, **in_}
        for out, in_ in zip(
            sorted(transfers_out, key=lambda t: _position_of(t["element_out"])),
            sorted(transfers_in, key=lambda t: _position_of(t["element_in"])),
            strict=True,
        )
    ]


def sorted_by_position(
    priced_transfers: list[dict[str, int]],
) -> list[dict[str, int]]:
    """Re-pair priced transfers so the players in each one have the same position."""
    transfers_out, transfers_in = separate_transfers_in_or_out(priced_transfers)
    return pair_by_position(transfers_out, transfers_in)


def remove_duplicates(
    transfers_in: list[dict[str, int]], transfers_out: list[dict[str, int]]
) -> tuple[list[dict[str, int]], list[dict[str, int]]]:
    """
    Remove any players who are being both bought and sold.

    This can happen when replacing most of the squad at once.
    """
    t_in = [t["element_in"] for t in transfers_in]
    t_out = [t["element_out"] for t in transfers_out]
    dupes = set(t_in) & set(t_out)
    transfers_in = [t for t in transfers_in if t["element_in"] not in dupes]
    transfers_out = [t for t in transfers_out if t["element_out"] not in dupes]
    return transfers_in, transfers_out


def require_unstarted_entry(
    gameweek: int, fpl_team_id: int, fetcher: FPLDataFetcher
) -> None:
    """
    Check an entry has not played a gameweek yet, so can still change its whole squad.

    Raises:
        ConfigError: The entry has started, so replacing its squad would cost a large
            points hit.
    """
    if gameweek == 1 or get_entry_start_gameweek(fpl_team_id, fetcher) == gameweek:
        return
    msg = (
        f"The latest suggestions for FPL team {fpl_team_id} are for a new squad, but "
        "it already has one. Applying them would replace every player without a "
        "wildcard. Run `airsenal optimize transfers` first, with `--wildcard-gameweek "
        f"{gameweek}` if you want to rebuild your squad."
    )
    raise ConfigError(msg)


def build_init_priced_transfers(
    *, fpl_team_id: int | None = None, fetcher: FPLDataFetcher
) -> list[dict[str, int]]:
    """
    Create transfers that replace all the API's current picks. Requires login.

    Used before an entry's first gameweek, when there are no players to sell in the
    database. Call `require_unstarted_entry` first.
    """
    if not fpl_team_id:
        if not fetcher.FPL_TEAM_ID:
            msg = (
                "No FPL team ID. Pass fpl_team_id, or set FPL_TEAM_ID with "
                "`airsenal env set FPL_TEAM_ID <id>`."
            )
            raise ValueError(msg)
        fpl_team_id = fetcher.FPL_TEAM_ID

    current_squad = fetcher.get_current_picks(fpl_team_id)
    transfers_out = [
        {"element_out": el["element"], "selling_price": el["selling_price"]}
        for el in current_squad.values()
    ]

    transfer_in_suggestions = get_transfer_suggestions(
        season=CURRENT_SEASON, fpl_team_id=fpl_team_id, dbsession=get_session()
    )
    if len(transfers_out) != len(transfer_in_suggestions):
        msg = (
            "Number of transfers in and out don't match: "
            f"{len(transfer_in_suggestions)} {len(transfers_out)}"
        )
        raise RuntimeError(msg)
    now_cost = fetcher.get_player_summary_data()
    transfers_in = []
    for t in transfer_in_suggestions:
        api_id = require_api_id(require_player(t.player_id))
        price = now_cost[api_id]["now_cost"]
        transfers_in.append({"element_in": api_id, "purchase_price": price})
    # remove duplicates - can't add a player we already have
    transfers_in, transfers_out = remove_duplicates(transfers_in, transfers_out)
    return pair_by_position(transfers_out, transfers_in)


def transfer_chip(
    suggested: Chip | None,
    fpl_team_id: int,
    fetcher: FPLDataFetcher,
    *,
    dry_run: bool = False,
) -> Chip | None:
    """
    The wildcard or free hit to send with the transfers, if any.

    Raises:
        ChipUnavailableError: The suggested chip can't be played, so the transfers
            would cost a points hit.
    """
    try:
        entry_chips = fetcher.get_chips(fpl_team_id)
    except RemoteError:
        if not dry_run:
            raise
        logger.warning("Not logged in, so can't check which chips are available.")
        return suggested if suggested in TRANSFER_CHIPS else None
    return chip_to_send(suggested, TRANSFER_CHIPS, entry_chips)


def build_transfer_payload(
    priced_transfers: list[dict[str, int]],
    chip: Chip | None,
    gameweek: int,
    fetcher: FPLDataFetcher,
) -> dict[str, Any]:
    """
    The body of a transfers request, in the same format as the FPL website uses.

    Args:
        chip: A wildcard or free hit. With no chip, cancels one that is active but
            hasn't been used for any transfers yet.
    """
    if chip is not None and chip not in TRANSFER_CHIPS:
        msg = f"A {chip_label(chip)} can't be played with transfers"
        raise ValueError(msg)
    transfer_payload = {
        "chip": api_names_by_chip[chip] if chip else None,
        "entry": fetcher.FPL_TEAM_ID,
        "event": gameweek,
        "transfers": priced_transfers,
    }
    logger.debug("%s", transfer_payload)
    return transfer_payload


def make_transfers(
    fpl_team_id: int | None = None,
    skip_check: bool = False,
    dry_run: bool = False,
) -> bool | None:
    """
    Post the suggested transfers to the FPL entry.

    Returns None if there are no transfers to make, False if the user declined, and
    True if the transfers were posted (or would have been, for a `dry_run`).

    Args:
        skip_check: Post without asking. Ignored under `dry_run`.
        dry_run: Show the payload without posting it.

    Raises:
        ConfigError: The suggestions are for a new squad but the entry already has one,
            or need a chip that is not available.
    """
    suggested = get_suggested_transfers(fpl_team_id)
    if suggested is None:
        return None
    team_id = suggested.fpl_team_id

    fetcher = get_fetcher(team_id)
    chip = transfer_chip(suggested.chip_played, team_id, fetcher, dry_run=dry_run)
    if suggested.is_new_squad:
        require_unstarted_entry(suggested.gameweek, team_id, fetcher)
        logger.info("Making transfer list for starting team")
        priced_transfers = build_init_priced_transfers(
            fpl_team_id=team_id, fetcher=fetcher
        )
        pre_transfer_bank = None
        post_transfer_bank = None
    else:
        pre_transfer_bank = get_bank(fpl_team_id=team_id)
        priced_transfers = sorted_by_position(
            price_transfers(suggested.players_out, suggested.players_in, fetcher)
        )
        post_transfer_bank = bank_after_transfers(pre_transfer_bank, priced_transfers)

    print_output(
        team_id,
        suggested.gameweek,
        priced_transfers,
        pre_transfer_bank,
        post_transfer_bank,
    )

    transfer_req = build_transfer_payload(
        priced_transfers, chip, suggested.gameweek, fetcher
    )
    if dry_run:
        console.print("[bold]Dry run: this is what would be posted[/bold]")
        console.print(transfer_req)
        return True
    if skip_check or confirm_transfers(
        len(priced_transfers), chip, suggested.is_new_squad
    ):
        fetcher.post_transfers(transfer_req)
    else:
        logger.info(
            "Not applying transfers.  Can still choose starting 11 and captain."
        )
        return False
    return True
