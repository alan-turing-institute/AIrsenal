"""Tests for the integer programming squad optimizer, on the small test database."""

import random
import subprocess
import sys

import pytest
from sqlalchemy import delete, select

from airsenal.core.lookup import ConfigError
from airsenal.db.models import Fixture, Player, PlayerAttributes, PlayerPrediction
from airsenal.optimization.protocols import SquadRequest
from airsenal.optimization.squad_optimizers import (
    GeneticAlgorithmConfig,
    GeneticSquadOptimizer,
    MILPConfig,
    MILPSquadOptimizer,
    build_squad_optimizer,
    milp,
)
from airsenal.optimization.squad_score import (
    SquadScoringConfig,
    get_discounted_squad_score,
)
from airsenal.squad.squad import SubWeights
from tests.e2e.conftest import FUTURE_GAMEWEEKS, SEASON

TAG = "random_points"
# too little for the best players in every position, so the budget matters
BUDGET = 820


@pytest.fixture(scope="module")
def random_predictions(pipeline_db):
    """Different predicted points for every player and gameweek, with some zeros."""
    rng = random.Random(1)
    fixtures = pipeline_db.scalars(
        select(Fixture).where(Fixture.season == SEASON)
    ).all()
    teams = dict(
        pipeline_db.execute(
            select(PlayerAttributes.player_id, PlayerAttributes.team).where(
                PlayerAttributes.season == SEASON, PlayerAttributes.gameweek == 1
            )
        ).all()
    )
    for player_id in pipeline_db.scalars(select(Player.player_id)).all():
        for fixture in fixtures:
            if teams[player_id] in (fixture.home_team, fixture.away_team):
                pipeline_db.add(
                    PlayerPrediction(
                        player_id=player_id,
                        fixture_id=fixture.fixture_id,
                        predicted_points=max(0, rng.uniform(-1, 8)),
                        tag=TAG,
                    )
                )
    pipeline_db.commit()
    yield pipeline_db
    # other tests use the same database
    pipeline_db.execute(delete(PlayerPrediction).where(PlayerPrediction.tag == TAG))
    pipeline_db.commit()


@pytest.fixture
def make_request(random_predictions):
    def _make_request(**kwargs):
        kwargs.setdefault("gameweeks", FUTURE_GAMEWEEKS)
        kwargs.setdefault("scoring", SquadScoringConfig(budget=BUDGET))
        return SquadRequest(
            tag=TAG, season=SEASON, dbsession=random_predictions, **kwargs
        )

    return _make_request


def score(squad, request):
    return get_discounted_squad_score(
        squad,
        request.gameweeks,
        request.tag,
        request.root_gameweek,
        request.bench_boost_gameweek,
        request.triple_captain_gameweek,
        sub_weights=request.scoring.sub_weights,
    )


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"bench_boost_gameweek": 2},
        {"triple_captain_gameweek": 1},
        {"gameweeks": [3], "root_gameweek": 1},
        {"scoring": SquadScoringConfig(budget=BUDGET, sub_weights=SubWeights.none())},
    ],
    ids=["no chip", "bench boost", "triple captain", "later gameweek", "no bench"],
)
def test_best_squad(make_request, options):
    """
    The solver reports the squad's real score, which the genetic algorithm can't beat.

    The first of these checks that the solver scores squads in the same way as
    `get_discounted_squad_score`, so the squad it picks is the best by that score too.
    """
    solver_scores = []
    request = make_request(progress=solver_scores.append, **options)

    squad = MILPSquadOptimizer().optimize(request)

    assert squad.is_complete()
    assert squad.budget >= 0
    assert solver_scores == [pytest.approx(score(squad, request))]

    genetic = GeneticSquadOptimizer(
        GeneticAlgorithmConfig(population_size=50, n_generations=20, random_state=0)
    ).optimize(make_request(**options))
    assert score(squad, request) >= score(genetic, request) - 1e-6


def test_no_affordable_squad(make_request):
    with pytest.raises(ValueError, match="no legal squad within £10"):
        MILPSquadOptimizer().optimize(
            make_request(scoring=SquadScoringConfig(budget=100))
        )


def test_keeps_players_without_points_if_needed(make_request, monkeypatch):
    """A position is only limited to players with points if enough of them have any."""
    monkeypatch.setattr(
        milp,
        "get_predicted_points_for_player",
        lambda *_args, **_kwargs: dict.fromkeys(FUTURE_GAMEWEEKS, 0.0),
    )
    assert MILPSquadOptimizer().optimize(make_request()).is_complete()


def test_out_of_time_with_a_squad(make_request, monkeypatch, caplog):
    """The best squad so far is used, with a warning that it may not be the best."""
    real_milp = milp.milp

    def stopped_early(*args, **kwargs):
        result = real_milp(*args, **kwargs)
        result.status = milp.OUT_OF_TIME
        result.mip_gap = 0.025
        return result

    monkeypatch.setattr(milp, "milp", stopped_early)
    # AIrsenal's loggers don't pass messages on to the root logger
    monkeypatch.setattr(milp.logger, "handlers", [caplog.handler])

    assert MILPSquadOptimizer().optimize(make_request()).is_complete()
    assert "at most 2.5% higher" in caplog.text


def test_out_of_time_without_a_squad(make_request):
    with pytest.raises(RuntimeError, match="no squad in 0 seconds"):
        MILPSquadOptimizer(MILPConfig(time_limit=0)).optimize(make_request())


# Solves a program that needs branching, as HiGHS only uses its threads for that, and
# then solves it again in a forked process.
SOLVE_THEN_FORK = """
import multiprocessing
import random
import sys

from airsenal.optimization.squad_optimizers import milp


def solve():
    rng = random.Random(0)
    program = milp._YesNoProgram()
    variables = [program.add_variable(rng.randint(1, 100)) for _ in range(40)]
    for _ in range(20):
        weights = {variable: rng.randint(1, 100) for variable in variables}
        program.limit(weights, 0, sum(weights.values()) / 3)
    assert program.solve(milp.MILPConfig()).status == milp.SOLVED


solve()
worker = multiprocessing.get_context("fork").Process(target=solve)
worker.start()
worker.join(timeout=20)
if worker.is_alive():
    worker.kill()
    sys.exit("the forked process deadlocked")
sys.exit(worker.exitcode)
"""


def test_solver_works_in_a_forked_process():
    """
    A forked process can use the solver after its parent has.

    This happens in a replay: the first squad is picked in the main process, and later
    wildcards in the transfer search's workers. HiGHS's thread pool would deadlock them.

    This runs in a new process, as forking is not safe once other tests have used jax.
    """
    result = subprocess.run(
        [sys.executable, "-c", SOLVE_THEN_FORK],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_genetic_algorithm_flags_are_rejected():
    for flag in ({"n_generations": 5}, {"population_size": 5}):
        with pytest.raises(ConfigError, match="genetic algorithm"):
            build_squad_optimizer("milp", **flag)
