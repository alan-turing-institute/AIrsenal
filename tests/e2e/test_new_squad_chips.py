"""Tests for picking a new squad that suits the chips played, on the test database."""

import pytest
from sqlalchemy import select

from airsenal.apply.chips import suggested_chip
from airsenal.db.models import OptimizationRun
from airsenal.game.enums import Chip
from airsenal.optimization import new_squad_plan
from airsenal.optimization.moves import ChipGameweeks
from airsenal.optimization.new_squad_plan import best_new_squad
from airsenal.optimization.protocols import SquadRequest
from airsenal.optimization.run_squad import build_new_squad
from airsenal.optimization.squad_optimizers import MILPSquadOptimizer
from airsenal.optimization.squad_score import SquadScoringConfig
from tests.e2e.conftest import FUTURE_GAMEWEEKS, RANDOM_POINTS_TAG, SEASON

CHIPS = [str(chip) for chip in Chip]
SCORING = SquadScoringConfig(budget=820)
TEAM_ID = 97531


@pytest.fixture
def plan_for(random_predictions):
    def _plan_for(**chips):
        return best_new_squad(
            MILPSquadOptimizer(),
            SquadRequest(
                gameweeks=FUTURE_GAMEWEEKS,
                tag=RANDOM_POINTS_TAG,
                season=SEASON,
                scoring=SCORING,
                dbsession=random_predictions,
            ),
            ChipGameweeks(**chips),
        )

    return _plan_for


@pytest.mark.parametrize("chip", CHIPS)
def test_any_gameweek_finds_best(plan_for, chip):
    """Playing a chip in any gameweek gives the best score of the set gameweeks."""
    _, no_chip = plan_for()
    scores = {
        gameweek: plan_for(**{chip: gameweek})[1].total_score
        for gameweek in FUTURE_GAMEWEEKS
    }

    _, best = plan_for(**{chip: 0})

    assert best.total_score == pytest.approx(max(scores.values()))
    assert best.total_score > no_chip.total_score
    played_in = [gameweek for gameweek, chip in best.chips_by_gameweek if chip]
    assert scores[played_in[0]] == pytest.approx(best.total_score)


def test_first_squad_ignores_gameweeks_after_wildcard(plan_for):
    """The first squad is the best for the first gameweek only."""
    _, best = plan_for(wildcard=2)
    alone, _ = plan_for(wildcard=2, triple_captain=3)
    first = best.outcomes[0]
    assert first.points > plan_for()[1].outcomes[0].points
    # a chip played after the wildcard makes no difference to it
    assert {p.player_id for p in alone.players} == {
        p.player_id for p in plan_for(wildcard=2)[0].players
    }


def test_squad_is_kept_after_free_hit(plan_for):
    """The players changed by a free hit are for that gameweek only."""
    squad, plan = plan_for(free_hit=2)
    _, free_hit, after = plan.outcomes

    assert free_hit.players_in
    assert set(free_hit.players_out) <= {p.player_id for p in squad.players}
    assert after.players_in == after.players_out == ()


def test_chip_is_saved_with_suggestion(random_predictions):
    """The first gameweek's chip is saved, even if its gameweek wasn't set."""
    build_new_squad(
        tag=RANDOM_POINTS_TAG,
        gameweeks=FUTURE_GAMEWEEKS[:1],  # so the chip must be played in it
        season=SEASON,
        fpl_team_id=TEAM_ID,
        scoring=SCORING,
        chips=ChipGameweeks(bench_boost=0),
    )
    chip = random_predictions.scalars(
        select(OptimizationRun.chip_played).where(
            OptimizationRun.fpl_team_id == TEAM_ID
        )
    ).one()
    assert chip == "bench_boost"
    # so it is played when the lineup is set
    assert suggested_chip(FUTURE_GAMEWEEKS[0], TEAM_ID) is Chip.BENCH_BOOST


@pytest.mark.parametrize("chip", ["bench_boost", "triple_captain"])
def test_new_squad_suits_heuristic(plan_for, monkeypatch, chip):
    """A chip the heuristic plays is treated like one with a set gameweek."""
    without_chips, _ = plan_for()
    calls = []

    def play_first(squad, available, gameweeks, *_args, **kwargs):
        calls.append((squad, available, kwargs))
        return ChipGameweeks(**{chip: gameweeks[0]})

    monkeypatch.setattr(new_squad_plan, "heuristic_chip_gameweeks", play_first)

    _, plan = plan_for(heuristic=True, played=((1, Chip.WILDCARD),))

    ((squad, available, kwargs),) = calls
    assert {p.player_id for p in squad.players} == {
        p.player_id for p in without_chips.players
    }
    assert available == set(Chip) - {Chip.WILDCARD}
    assert kwargs["is_new_squad"]
    assert plan.outcomes[0].chip == chip
    expected = plan_for(**{chip: FUTURE_GAMEWEEKS[0]})[1].total_score
    assert plan.total_score == pytest.approx(expected)
