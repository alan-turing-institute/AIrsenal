"""Tests for saving a transfer plan or a new squad to the database."""

from dataclasses import dataclass

from sqlalchemy import select

from airsenal.db.models import OptimizationRun, TransferSuggestion
from airsenal.game.enums import Chip
from airsenal.optimization.moves import GameweekMove
from airsenal.optimization.persist import (
    fill_initial_suggestion_table,
    fill_suggestion_table,
)
from airsenal.optimization.plan import GameweekOutcome, Plan
from tests.conftest import session_scope

# next_gameweek() is always 1 in the tests, so use something different to that
FUTURE_GAMEWEEK = 7

# not used by any other tests, so we can find the rows added here
FPL_TEAM_ID = 987654


@dataclass
class FakePlayer:
    player_id: int


class FakeSquad:
    """The parts of a Squad used by `fill_initial_suggestion_table`."""

    def __init__(self, n_players: int = 15) -> None:
        self.players = [FakePlayer(player_id=i) for i in range(n_players)]

    # signature matches Squad.get_expected_points, which is called positionally
    def get_expected_points(self, gameweek: int, tag: str) -> float:  # noqa: ARG002
        return 50.0


def test_initial_suggestions_have_requested_gameweek():
    """
    Rows have the gameweek the squad was built for, not `next_gameweek()`.

    Otherwise replays would save their suggestions with the wrong gameweek.
    """
    with session_scope() as ts:
        fill_initial_suggestion_table(
            FakeSquad(),
            fpl_team_id=FPL_TEAM_ID,
            tag="test_initial_suggestion_gameweek",
            season="2324",
            gameweek=FUTURE_GAMEWEEK,
            dbsession=ts,
        )
        # read inside the session: fill_* commits, which expires the instances
        gameweeks = ts.scalars(
            select(TransferSuggestion.gameweek).where(
                TransferSuggestion.fpl_team_id == FPL_TEAM_ID
            )
        ).all()

    assert len(gameweeks) == 15
    assert set(gameweeks) == {FUTURE_GAMEWEEK}


def plan(gameweek: int, players_in, players_out, chip=None, points=100.0) -> Plan:
    return Plan(
        root_gameweek=gameweek,
        outcomes=(
            GameweekOutcome(
                gameweek=gameweek,
                move=GameweekMove(n_transfers=len(players_in), chip=chip),
                points=points,
                discount_factor=1.0,
                points_hit=0,
                free_transfers=1,
                players_in=tuple(players_in),
                players_out=tuple(players_out),
            ),
        ),
    )


def suggestions_for(dbsession, fpl_team_id):
    """(player_id, in_or_out, gameweek, chip_played) for one team's rows."""
    return sorted(
        dbsession.execute(
            select(
                TransferSuggestion.player_id,
                TransferSuggestion.in_or_out,
                TransferSuggestion.gameweek,
                TransferSuggestion.chip_played,
            ).where(TransferSuggestion.fpl_team_id == fpl_team_id)
        ).all()
    )


def test_plan_has_one_row_per_player_transferred():
    fpl_team_id = 987655
    with session_scope() as ts:
        fill_suggestion_table(
            baseline_score=60.0,
            best_plan=plan(4, players_in=[11, 12], players_out=[21, 22]),
            season="2324",
            fpl_team_id=fpl_team_id,
            dbsession=ts,
        )
        rows = suggestions_for(ts, fpl_team_id)

    assert rows == [
        (11, 1, 4, None),
        (12, 1, 4, None),
        (21, -1, 4, None),
        (22, -1, 4, None),
    ]


def test_every_row_has_points_gain_over_baseline():
    fpl_team_id = 987656
    with session_scope() as ts:
        fill_suggestion_table(
            baseline_score=60.0,
            best_plan=plan(4, players_in=[11], players_out=[21], points=100.0),
            season="2324",
            fpl_team_id=fpl_team_id,
            dbsession=ts,
        )
        gains = ts.scalars(
            select(TransferSuggestion.points_gain).where(
                TransferSuggestion.fpl_team_id == fpl_team_id
            )
        ).all()

    assert set(gains) == {40.0}


def test_rows_have_chip_played():
    fpl_team_id = 987657
    with session_scope() as ts:
        fill_suggestion_table(
            baseline_score=0.0,
            best_plan=plan(
                6, players_in=[11], players_out=[21], chip=Chip.TRIPLE_CAPTAIN
            ),
            season="2324",
            fpl_team_id=fpl_team_id,
            dbsession=ts,
        )
        rows = suggestions_for(ts, fpl_team_id)

    assert {row[3] for row in rows} == {str(Chip.TRIPLE_CAPTAIN)}


def run_for(dbsession, fpl_team_id):
    """(gameweek, chip_played, is_new_squad) for one team's only run."""
    return dbsession.execute(
        select(
            OptimizationRun.gameweek,
            OptimizationRun.chip_played,
            OptimizationRun.is_new_squad,
        ).where(OptimizationRun.fpl_team_id == fpl_team_id)
    ).one()


def test_run_saved_without_transfers():
    """The run and its chip are saved even if no players are transferred."""
    fpl_team_id = 987658
    with session_scope() as ts:
        fill_suggestion_table(
            baseline_score=0.0,
            best_plan=plan(6, players_in=[], players_out=[], chip=Chip.BENCH_BOOST),
            season="2324",
            fpl_team_id=fpl_team_id,
            dbsession=ts,
        )
        assert suggestions_for(ts, fpl_team_id) == []
        assert tuple(run_for(ts, fpl_team_id)) == (6, "bench_boost", False)


def test_run_saved_for_new_squad():
    fpl_team_id = 987659
    with session_scope() as ts:
        fill_initial_suggestion_table(
            FakeSquad(),
            chip=Chip.BENCH_BOOST,
            fpl_team_id=fpl_team_id,
            tag="test_new_squad_run",
            season="2324",
            gameweek=FUTURE_GAMEWEEK,
            dbsession=ts,
        )
        assert tuple(run_for(ts, fpl_team_id)) == (
            FUTURE_GAMEWEEK,
            "bench_boost",
            True,
        )
