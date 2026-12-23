"""Tests for running the transfer search, and the prices of a plan's transfers."""

import pytest

from airsenal.core.lookup import ConfigError
from airsenal.entry.history import NoSquadError
from airsenal.game.enums import Chip
from airsenal.game.season import CURRENT_SEASON
from airsenal.optimization import run_transfers as rt
from airsenal.optimization.moves import ChipGameweeks, GameweekChips, GameweekMove
from airsenal.optimization.plan import (
    GameweekOutcome,
    Plan,
    TransferSearchResult,
)
from airsenal.optimization.run_transfers import run_optimization, transfer_rows
from airsenal.squad.squad import Squad
from tests.conftest import session_scope

STARTING_IDS = tuple(range(15))
FREE_HIT_IDS = tuple(range(15, 30))


def _squad(dbsession):
    squad = Squad(season=CURRENT_SEASON)
    for player_id in STARTING_IDS:
        squad.add_player(
            player_id, check_budget=False, check_team=False, dbsession=dbsession
        )
    return squad


def _outcome(gameweek, move, players_out, players_in):
    return GameweekOutcome(
        gameweek=gameweek,
        move=move,
        points=0.0,
        discount_factor=1.0,
        points_hit=0,
        free_transfers=1,
        players_in=players_in,
        players_out=players_out,
    )


def test_transfer_rows_after_free_hit(fill_players):
    """
    The squad goes back to how it was in the gameweek after a free hit.

    Otherwise the next transfer could sell a player who isn't in the free hit squad. The
    search also does this (`GameweekMove.carry_forward`).
    """
    with session_scope() as ts:
        plan = Plan(
            root_gameweek=1,
            outcomes=(
                _outcome(
                    1,
                    GameweekMove(chip=Chip.FREE_HIT),
                    STARTING_IDS,
                    FREE_HIT_IDS,
                ),
                _outcome(2, GameweekMove(1), (0,), (30,)),
            ),
        )
        rows = transfer_rows(
            plan, _squad(ts), season=CURRENT_SEASON, use_api=False, dbsession=ts
        )

    # 15 for the free hit, then one transfer from the original squad
    assert len(rows) == 16
    assert rows[-1].gameweek == 2
    assert rows[-1].sale_price is not None


def test_transfer_rows_after_wildcard(fill_players):
    """The next gameweek's transfers are made from the wildcard squad."""
    with session_scope() as ts:
        plan = Plan(
            root_gameweek=1,
            outcomes=(
                _outcome(
                    1,
                    GameweekMove(chip=Chip.WILDCARD),
                    STARTING_IDS,
                    FREE_HIT_IDS,
                ),
                _outcome(2, GameweekMove(1), (15,), (30,)),
            ),
        )
        rows = transfer_rows(
            plan, _squad(ts), season=CURRENT_SEASON, use_api=False, dbsession=ts
        )

    assert len(rows) == 16
    assert rows[-1].gameweek == 2


def test_transfer_rows_with_partial_wildcard(fill_players):
    """The players in and out on a wildcard may be in a different position order."""
    with session_scope() as ts:
        plan = Plan(
            root_gameweek=1,
            outcomes=(
                # out GKP, DEF, MID; in MID, GKP, DEF
                _outcome(1, GameweekMove(chip=Chip.WILDCARD), (1, 6, 11), (22, 16, 21)),
                _outcome(2, GameweekMove(1), (22,), (37,)),
            ),
        )
        rows = transfer_rows(
            plan, _squad(ts), season=CURRENT_SEASON, use_api=False, dbsession=ts
        )

    assert len(rows) == 4
    assert rows[-1].gameweek == 2
    assert rows[-1].player_out == "Wendall"


class RecordingOptimizer:
    """A fake optimizer that always returns the same result, without searching."""

    def __init__(self, plan: Plan) -> None:
        self.result = TransferSearchResult(best=plan, baseline=plan)
        self.requests = []

    def search(self, request) -> TransferSearchResult:
        self.requests.append(request)
        return self.result


def _stub_reporting(monkeypatch, posted, dbsession):
    """Replace everything run_optimization does to print, save and post results."""
    monkeypatch.setattr(rt, "get_fetcher", lambda *a, **k: None)
    monkeypatch.setattr(rt, "get_starting_squad", lambda *a, **k: _squad(dbsession))
    monkeypatch.setattr(rt, "get_free_transfers", lambda *a, **k: 1)
    monkeypatch.setattr(rt, "fill_suggestion_table", lambda *a, **k: None)
    monkeypatch.setattr(rt, "fill_transaction_table", lambda *a, **k: None)
    monkeypatch.setattr(rt, "transfer_rows", lambda *a, **k: [])
    monkeypatch.setattr(
        rt, "squad_for_next_gameweek", lambda *a, **k: _squad(dbsession)
    )
    monkeypatch.setattr(rt, "formation_table", lambda *a, **k: "")
    monkeypatch.setattr(rt, "lineup_strings", lambda *a, **k: [])
    monkeypatch.setattr(rt, "discord_payload", lambda *a, **k: {})
    monkeypatch.setattr(rt, "print_result_panel", lambda *a, **k: None)
    monkeypatch.setattr(rt, "print_plan_table", lambda *a, **k: None)
    monkeypatch.setattr(rt, "print_transfer_table", lambda *a, **k: None)
    monkeypatch.setattr(rt, "post_webhook", lambda *a, **k: posted.append(True) or True)


@pytest.mark.parametrize(("is_replay", "n_posts"), [(False, 1), (True, 0)])
def test_replay_does_not_post_to_discord(monkeypatch, fill_players, is_replay, n_posts):
    """
    Replays don't post their transfers to Discord.

    Otherwise they would post transfers for every gameweek of a past season.
    """
    plan = Plan(root_gameweek=1, outcomes=(_outcome(1, GameweekMove(1), (0,), (30,)),))
    posted: list[bool] = []
    with session_scope() as ts:
        _stub_reporting(monkeypatch, posted, ts)
        run_optimization(
            gameweeks=[1],
            tag="test_replay_webhook",
            season=CURRENT_SEASON,
            fpl_team_id=4321,
            optimizer=RecordingOptimizer(plan),
            is_replay=is_replay,
        )

    assert len(posted) == n_posts


def test_search_uses_chips_from_heuristic(monkeypatch, fill_players):
    """The search must play the heuristic's chips, and knows which have been used."""
    decided = []

    def decide_chips(squad, available, gameweeks, tag, season=None, active=None):
        decided.append(available)
        return [(1, None, ""), (2, Chip.FREE_HIT, "a blank")]

    monkeypatch.setattr(rt, "decide_chips", decide_chips)
    plan = Plan(root_gameweek=1, outcomes=(_outcome(1, GameweekMove(1), (0,), (30,)),))
    optimizer = RecordingOptimizer(plan)
    played = ((1, Chip.WILDCARD),)
    with session_scope() as ts:
        _stub_reporting(monkeypatch, [], ts)
        run_optimization(
            gameweeks=[1, 2],
            tag="test_chip_heuristic",
            season="2526",
            fpl_team_id=4321,
            chips=ChipGameweeks(free_hit=0, played=played, heuristic=True),
            optimizer=optimizer,
            is_replay=True,
        )

    assert decided == [frozenset(Chip) - {Chip.WILDCARD}]
    (request,) = optimizer.requests
    assert request.chip_schedule.for_gameweek(1) == GameweekChips()
    assert request.chip_schedule.for_gameweek(2) == GameweekChips(
        chip_to_play=Chip.FREE_HIT
    )
    assert request.chips_played == played


class _RecordingSquad:
    """A fake Squad that records the gameweek used for each transfer's price."""

    def __init__(self):
        self.removed_in = []
        self.added_in = []

    def remove_player(self, player_id, price=None, gameweek=None, **kwargs):  # noqa: ARG002
        self.removed_in.append(gameweek)
        return True

    def add_player(self, player, price=None, gameweek=None, **kwargs):  # noqa: ARG002
        self.added_in.append(gameweek)
        return True


def test_new_squad_uses_prices_from_transfer_gameweek(monkeypatch):
    """
    Prices are from the gameweek of the transfer, not the current gameweek.

    `Squad.add_player` and `Squad.remove_player` use `next_gameweek()` by default. In a
    replay of a past season, this would give prices and clubs from the wrong gameweek.
    """
    recorder = _RecordingSquad()
    monkeypatch.setattr(rt, "get_starting_squad", lambda **kwargs: recorder)
    plan = Plan(root_gameweek=7, outcomes=(_outcome(7, GameweekMove(1), (0,), (30,)),))

    rt.squad_for_next_gameweek(plan, season="2223")

    assert recorder.removed_in == [7]
    assert recorder.added_in == [7]


def test_new_squad_uses_selling_prices_from_api(monkeypatch):
    """Selling prices for the current squad are from the API, as in the search."""
    sold_for = []

    class _Squad(_RecordingSquad):
        def get_player_from_id(self, player_id):
            return player_id

        def remove_player(self, player_id, price=None, gameweek=None, **kwargs):
            sold_for.append(price)
            return super().remove_player(player_id, price, gameweek)

    monkeypatch.setattr(rt, "entry_sell_price", lambda _player, **kwargs: 62)
    monkeypatch.setattr(rt, "get_starting_squad", lambda **kwargs: _Squad())
    plan = Plan(root_gameweek=7, outcomes=(_outcome(7, GameweekMove(1), (0,), (30,)),))

    rt.squad_for_next_gameweek(plan, use_api=True)

    assert sold_for == [62]


def test_player_who_cannot_be_added_raises(monkeypatch):
    """
    There is an error if a player can't be added to the squad.

    For example, if a selling price is wrong there may not be enough money for all the
    players on a wildcard. We should not return an incomplete squad.
    """

    class _FullSquad(_RecordingSquad):
        budget = 0

        def add_player(self, player, price=None, gameweek=None, **kwargs):  # noqa: ARG002
            return False

    monkeypatch.setattr(rt, "get_starting_squad", lambda **kwargs: _FullSquad())
    plan = Plan(root_gameweek=7, outcomes=(_outcome(7, GameweekMove(1), (0,), (30,)),))

    with pytest.raises(RuntimeError, match="Could not add player 30"):
        rt.squad_for_next_gameweek(plan, season="2223")


def _optimize_without_squad(monkeypatch, error, gameweek, is_replay=False):
    """Run the optimization when getting the starting squad fails with `error`."""
    built = []

    def fail(**kwargs):
        raise error

    monkeypatch.setattr(rt, "get_fetcher", lambda *a, **k: None)
    monkeypatch.setattr(rt, "get_starting_squad", fail)
    monkeypatch.setattr(rt, "build_new_squad", lambda **k: built.append(k))
    run_optimization(
        gameweeks=[gameweek],
        tag="test_no_squad",
        season=CURRENT_SEASON,
        fpl_team_id=4321,
        is_replay=is_replay,
    )
    return built


@pytest.mark.parametrize(("gameweek", "is_replay"), [(1, False), (1, True), (5, True)])
def test_new_squad_built_if_there_is_none(monkeypatch, gameweek, is_replay):
    error = NoSquadError("none")
    assert len(_optimize_without_squad(monkeypatch, error, gameweek, is_replay)) == 1


def test_missing_squad_mid_season_raises(monkeypatch):
    """The real entry has a squad, so failing to load it is an error."""
    with pytest.raises(ConfigError, match="Could not get the current squad"):
        _optimize_without_squad(monkeypatch, NoSquadError("none"), gameweek=5)


@pytest.mark.parametrize("error", [ValueError("bad data"), TypeError("bad data")])
def test_other_errors_do_not_build_new_squad(monkeypatch, error):
    with pytest.raises(type(error), match="bad data"):
        _optimize_without_squad(monkeypatch, error, gameweek=1)
