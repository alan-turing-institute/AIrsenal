"""
Tests for the whole pipeline, using a database small enough to run in seconds.

These check that the stages work together: the optimisation can use the predictions
from the database, and produces a legal squad.

The `constant` team and player models are used, as they are quick to fit.
"""

import math

import pytest
from sqlalchemy import select

from airsenal.db.models import Fixture, Player, PlayerPrediction, Result
from airsenal.db.queries.predictions import get_predicted_points
from airsenal.game.enums import Position
from airsenal.optimization.moves import GameweekMove
from airsenal.optimization.protocols import TransferRequest
from airsenal.optimization.squad_optimizers import GeneticAlgorithmConfig
from airsenal.optimization.squad_optimizers.genetic_algorithm import (
    make_new_squad,
)
from airsenal.optimization.squad_score import SquadScoringConfig
from airsenal.optimization.strategies import DEFAULT_STRATEGIES
from airsenal.optimization.transfer_optimizers.branches import make_best_transfers
from airsenal.prediction.player_models import (
    build_player_model,
)
from airsenal.prediction.points_models import ComponentPointsModel
from airsenal.prediction.run import make_predictedscore_table
from airsenal.prediction.team_models import (
    build_team_model,
)
from airsenal.squad.squad import SubWeights
from tests.e2e.conftest import FUTURE_GAMEWEEKS, SEASON, SQUAD_SHAPE, TEAMS

BUDGET = 1000
SQUAD_SIZE = 15
MAX_PER_TEAM = 3
FORMATION = {Position.GKP: 2, Position.DEF: 5, Position.MID: 5, Position.FWD: 3}


def test_database_is_populated(pipeline_db):
    assert len(pipeline_db.scalars(select(Player)).all()) == sum(SQUAD_SHAPE.values())
    fixtures = pipeline_db.scalars(select(Fixture)).all()
    # 4 fixtures per gameweek, over two past seasons and the current one
    assert len(fixtures) == 4 * (8 + 8 + len(FUTURE_GAMEWEEKS))
    # only the past seasons have been played
    assert len(pipeline_db.scalars(select(Result)).all()) == 4 * 16


@pytest.fixture(scope="module")
def prediction_tag(pipeline_db):
    """Run the predictions once, and return their tag."""
    return make_predictedscore_table(
        gameweeks=FUTURE_GAMEWEEKS,
        season=SEASON,
        points_model=ComponentPointsModel(
            team_model=build_team_model("constant"),
            player_model=build_player_model("constant"),
        ),
        dbsession=pipeline_db,
    )


def test_predictions_have_one_tag(pipeline_db, prediction_tag):
    """
    All the predictions from one run have the same tag.

    Only the current season is checked, as other e2e tests use the same database and
    `backtest_points` adds predictions for past seasons.
    """
    tags = set(
        pipeline_db.scalars(
            select(PlayerPrediction.tag)
            .join(Fixture, PlayerPrediction.fixture_id == Fixture.fixture_id)
            .where(Fixture.season == SEASON)
        ).all()
    )
    assert tags == {prediction_tag}


def test_predictions_cover_every_player_and_gameweek(pipeline_db, prediction_tag):
    predictions = pipeline_db.scalars(
        select(PlayerPrediction).where(PlayerPrediction.tag == prediction_tag)
    ).all()
    assert predictions

    gameweeks = {p.fixture.gameweek for p in predictions}
    assert gameweeks == set(FUTURE_GAMEWEEKS)


def test_predicted_points_are_finite_and_non_negative(pipeline_db, prediction_tag):
    # A NaN would not cause an error, but the optimiser would treat it as the best score
    points = pipeline_db.scalars(
        select(PlayerPrediction.predicted_points).where(
            PlayerPrediction.tag == prediction_tag
        )
    ).all()
    assert all(math.isfinite(p) for p in points)
    assert all(p >= 0 for p in points)


def test_optimizer_can_get_predictions(pipeline_db, prediction_tag):
    # This is the query used by the optimiser
    points = get_predicted_points(
        FUTURE_GAMEWEEKS, tag=prediction_tag, season=SEASON, dbsession=pipeline_db
    )
    assert points
    assert all(math.isfinite(p) for _, p in points)


@pytest.fixture(scope="module")
def squad(pipeline_db, prediction_tag):
    """Build a squad from the predictions, with a very small search."""
    return make_new_squad(
        FUTURE_GAMEWEEKS,
        prediction_tag,
        season=SEASON,
        scoring=SquadScoringConfig(budget=BUDGET, sub_weights=SubWeights()),
        ga_config=GeneticAlgorithmConfig(
            population_size=20, generations=5, random_state=0, verbose=False
        ),
        dbsession=pipeline_db,
    )


def test_squad_is_complete(squad):
    assert squad is not None
    assert len(squad.players) == SQUAD_SIZE


def test_squad_has_correct_positions(squad):
    counts = dict.fromkeys(Position, 0)
    for player in squad.players:
        counts[Position(player.position)] += 1
    assert counts == FORMATION


def test_squad_is_within_budget(squad):
    spent = sum(player.purchase_price for player in squad.players)
    assert spent <= BUDGET


def test_squad_has_at_most_three_players_per_team(squad):
    per_team = dict.fromkeys(TEAMS, 0)
    for player in squad.players:
        per_team[player.team] += 1
    assert max(per_team.values()) <= MAX_PER_TEAM


def test_squad_has_no_duplicates(squad):
    ids = [player.player_id for player in squad.players]
    assert len(ids) == len(set(ids))


# --- transfers ---------------------------------------------------------------
#
# These check the search done for one node of the tree. The tree itself is tested in
# tests/optimization/ and test_transfer_search.py.


def _request(move, squad, prediction_tag, num_iterations=100):
    return TransferRequest(
        move=move,
        squad=squad,
        tag=prediction_tag,
        gameweeks=FUTURE_GAMEWEEKS[:2],
        root_gameweek=FUTURE_GAMEWEEKS[0],
        season=SEASON,
        num_iterations=num_iterations,
    )


def _best_transfers(request):
    """Find the best transfers for one node of the tree."""
    return make_best_transfers(request, DEFAULT_STRATEGIES.create(request.move))


@pytest.fixture(scope="module")
def transfer_result(pipeline_db, prediction_tag, squad):
    return _best_transfers(_request(GameweekMove(1), squad, prediction_tag, 5))


def test_same_number_of_transfers_in_and_out(transfer_result):
    _, proposal, _ = transfer_result
    assert len(proposal.players_in) == len(proposal.players_out) == 1


def test_no_player_transferred_both_in_and_out(transfer_result):
    _, proposal, _ = transfer_result
    assert not set(proposal.players_in) & set(proposal.players_out)


def test_squad_after_transfer_has_correct_positions(transfer_result):
    new_squad, _, _ = transfer_result
    assert len(new_squad.players) == SQUAD_SIZE
    counts = dict.fromkeys(Position, 0)
    for player in new_squad.players:
        counts[Position(player.position)] += 1
    assert counts == FORMATION


def test_transfer_score_is_finite_and_positive(transfer_result):
    _, _, points = transfer_result
    assert math.isfinite(points)
    assert points > 0


def test_best_transfer_at_least_as_good_as_no_transfers(
    pipeline_db, prediction_tag, squad
):
    """
    The best single transfer is at least as good as making no transfers.

    The search includes keeping every player. If its result is worse than that, the
    squad is being scored differently after the search.
    """
    _, _, baseline = _best_transfers(_request(GameweekMove(0), squad, prediction_tag))
    _, _, improved = _best_transfers(
        _request(GameweekMove(1), squad, prediction_tag, 5)
    )
    assert improved >= baseline
