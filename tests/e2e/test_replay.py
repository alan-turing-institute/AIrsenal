"""
Replaying a past season.

`airsenal replay` is used to test how well different settings do on past seasons. These
replay a few gameweeks in the test database, with a very small squad search and a fake
transfer search, so they are quick to run.
"""

import json
from dataclasses import replace
from typing import ClassVar

import pytest

from airsenal.game.enums import Chip
from airsenal.optimization.moves import ChipGameweeks, GameweekMove
from airsenal.optimization.plan import GameweekOutcome, Plan, TransferSearchResult
from airsenal.optimization.squad_optimizers import (
    GeneticAlgorithmConfig,
    GeneticSquadOptimizer,
)
from airsenal.pipeline import (
    AIrsenalPipeline,
    PipelineSettings,
    ReplayResult,
    ReplaySettings,
    replay_season,
    run_replays,
)
from airsenal.pipeline.replay import _gameweek_outcome
from airsenal.prediction.player_models import build_player_model
from airsenal.prediction.points_models import ComponentPointsModel
from airsenal.prediction.team_models import build_team_model
from tests.e2e.conftest import GAMEWEEKS_PER_PAST_SEASON, PAST_SEASONS

REPLAY_SEASON = PAST_SEASONS[-1]
TEAM_ID = -1
FIRST_GAMEWEEK = 1
LAST_GAMEWEEK = 2


class NoTransferOptimizer:
    """
    A TransferOptimizer that never makes any transfers.

    These tests are for the replay rather than the search, so the starting squad is
    kept for every gameweek.
    """

    def search(self, request):
        plan = Plan(
            root_gameweek=request.gameweeks[0],
            outcomes=tuple(
                GameweekOutcome(
                    gameweek=gameweek,
                    move=GameweekMove(),
                    points=0.0,
                    discount_factor=1.0,
                    points_hit=0,
                    free_transfers=request.n_free_transfers,
                )
                for gameweek in request.gameweeks
            ),
        )
        return TransferSearchResult(best=plan, baseline=plan)


def _pipeline(**settings):
    return AIrsenalPipeline(
        points_model=ComponentPointsModel(
            team_model=build_team_model("constant"),
            player_model=build_player_model("constant"),
        ),
        squad_optimizer=GeneticSquadOptimizer(
            GeneticAlgorithmConfig(population_size=20, n_generations=5, random_state=0)
        ),
        transfer_optimizer=NoTransferOptimizer(),
        settings=PipelineSettings(
            **{
                "fpl_team_id": TEAM_ID,
                "season": REPLAY_SEASON,
                "n_gameweeks": 2,
                "refresh_database": False,
                "apply_transfers": False,
                **settings,
            }
        ),
    )


@pytest.fixture(scope="module")
def replayed(pipeline_db, tmp_path_factory):
    out = tmp_path_factory.mktemp("replay_out")
    result = replay_season(
        _pipeline(),
        ReplaySettings(
            gameweek_start=FIRST_GAMEWEEK,
            gameweek_end=LAST_GAMEWEEK,
            tag_prefix="test_replay",
            output_dir=out,
        ),
    )
    return result, out


def test_replay_returns_every_gameweek(replayed):
    result, _ = replayed
    assert result.season == REPLAY_SEASON
    assert [gameweek.gameweek for gameweek in result.gameweeks] == [
        FIRST_GAMEWEEK,
        LAST_GAMEWEEK,
    ]


def test_every_gameweek_has_full_team(replayed):
    result, _ = replayed
    for gameweek in result.gameweeks:
        assert len(gameweek.starting_11) == 11
        assert len(gameweek.subs) == 4
        assert gameweek.captain is not None
        assert gameweek.vice_captain != gameweek.captain


def test_totals_match_gameweeks(replayed):
    result, _ = replayed
    assert result.total_points == sum(
        gameweek.actual_points for gameweek in result.gameweeks
    )
    assert result.total_points_hit == sum(
        gameweek.points_hit for gameweek in result.gameweeks
    )
    assert result.mean_absolute_error >= 0


def test_result_includes_settings(replayed):
    """Replays save their settings, so they can be compared."""
    result, _ = replayed
    assert result.config["team_model"] == "ConstantTeamModel"
    assert result.config["player_model"] == "ConstantPlayerModel"
    assert result.config["transfer_optimizer"] == "NoTransferOptimizer"


def test_result_is_saved_to_given_file(replayed):
    result, out = replayed
    path = out / "test_replay.json"
    assert path.exists()
    written = json.loads(path.read_text())
    assert written["total_points"] == result.total_points
    assert written["config"] == result.config
    # the keys used by the replay plotting notebook
    assert set(written["gameweeks"][0]) >= {
        "gameweek",
        "starting_11",
        "subs",
        "captain",
    }


def test_mean_absolute_error_is_zero_without_gameweeks():
    """A replay with no gameweeks doesn't cause a ZeroDivisionError."""
    empty = ReplayResult(tag="t", season=REPLAY_SEASON, n_gameweeks=None, config={})
    assert empty.mean_absolute_error == 0.0
    assert empty.total_points == 0


def test_run_replays_returns_one_result_per_loop(pipeline_db, tmp_path_factory):
    out = tmp_path_factory.mktemp("replay_loop")
    results = run_replays(
        _pipeline(),
        ReplaySettings(
            gameweek_start=GAMEWEEKS_PER_PAST_SEASON,
            gameweek_end=GAMEWEEKS_PER_PAST_SEASON,
            output_dir=out,
            loop=2,
        ),
    )
    assert len(results) == 2
    assert len(list(out.glob("*.json"))) == len(results)


# ----------------------------------------------------------------- chips ---


class ChipRecordingSquad:
    """A squad that records the chip arguments used to score it."""

    players: ClassVar[list] = []

    def __init__(self):
        self.expected_calls = []
        self.actual_calls = []

    def get_expected_points(
        self, _tag, _gameweek, bench_boost=False, triple_captain=False
    ):
        self.expected_calls.append((bench_boost, triple_captain))
        return 0.0

    def get_actual_points(
        self, _gameweek, _season, triple_captain=False, bench_boost=False
    ):
        self.actual_calls.append((bench_boost, triple_captain))
        return 0


def _plan_playing(chip):
    return Plan(
        root_gameweek=1,
        outcomes=(
            GameweekOutcome(
                gameweek=1,
                move=GameweekMove(chip=chip),
                points=0.0,
                discount_factor=1.0,
                points_hit=0,
                free_transfers=1,
            ),
        ),
    )


@pytest.mark.parametrize(
    ("chip", "expected_flags"),
    [
        (Chip.BENCH_BOOST, (True, False)),
        (Chip.TRIPLE_CAPTAIN, (False, True)),
        (Chip.WILDCARD, (False, False)),
        (None, (False, False)),
    ],
)
def test_points_include_chip_played(chip, expected_flags):
    """
    The expected and actual points both include the chip.

    Otherwise a replay's `total_points` would be missing the extra points from its
    bench boost and triple captain.
    """
    squad = ChipRecordingSquad()
    row = _gameweek_outcome("tag", 1, squad, _plan_playing(chip), "2526")

    assert squad.expected_calls == [expected_flags]
    assert squad.actual_calls == [expected_flags]
    assert row.chip_played == (str(chip) if chip else None)


def test_chip_played_with_new_squad(pipeline_db, tmp_path):
    """A chip played in the first gameweek is recorded, and can't be played again."""
    optimizer = WildcardWheneverAllowed()
    pipeline = replace(
        _pipeline(chips=ChipGameweeks(bench_boost=FIRST_GAMEWEEK)),
        transfer_optimizer=optimizer,
    )

    result = replay_season(
        pipeline,
        ReplaySettings(
            gameweek_start=FIRST_GAMEWEEK,
            gameweek_end=LAST_GAMEWEEK,
            tag_prefix="test_replay_first_chip",
            output_dir=tmp_path,
        ),
    )

    assert result.gameweeks[0].chip_played == "bench_boost"
    assert optimizer.requests[0].chips_played == ((FIRST_GAMEWEEK, Chip.BENCH_BOOST),)


class WildcardWheneverAllowed:
    """A TransferOptimizer that plays a wildcard as soon as it is allowed to."""

    def __init__(self):
        self.requests = []

    def search(self, request):
        self.requests.append(request)
        gameweek = request.gameweeks[0]
        spent = request.chips_used_up(Plan(root_gameweek=gameweek), gameweek)
        allowed = request.chip_schedule.for_gameweek(gameweek).allows(
            Chip.WILDCARD, spent
        )
        plan = Plan(
            root_gameweek=gameweek,
            outcomes=tuple(
                GameweekOutcome(
                    gameweek=window_gameweek,
                    move=GameweekMove(
                        chip=Chip.WILDCARD
                        if allowed and window_gameweek == gameweek
                        else None
                    ),
                    points=0.0,
                    discount_factor=1.0,
                    points_hit=0,
                    free_transfers=request.n_free_transfers,
                )
                for window_gameweek in request.gameweeks
            ),
        )
        return TransferSearchResult(best=plan, baseline=plan)


def test_played_chips_are_not_available_again(pipeline_db, tmp_path):
    """
    Each gameweek's search knows which chips have already been played.

    Otherwise a replay could play a wildcard every gameweek.
    """
    optimizer = WildcardWheneverAllowed()
    pipeline = replace(
        _pipeline(chips=ChipGameweeks(wildcard=0)), transfer_optimizer=optimizer
    )

    result = replay_season(
        pipeline,
        ReplaySettings(
            gameweek_start=FIRST_GAMEWEEK,
            gameweek_end=FIRST_GAMEWEEK + 2,
            tag_prefix="test_replay_chips",
            output_dir=tmp_path,
        ),
    )

    chips = [gameweek.chip_played for gameweek in result.gameweeks]
    # a new squad is built in the first gameweek, and the wildcard is in the second
    assert chips == [None, "wildcard", None]
    assert optimizer.requests[-1].chips_played == ((2, Chip.WILDCARD),)


class FailingOptimizer:
    def search(self, request):  # noqa: ARG002
        msg = "the search broke"
        raise RuntimeError(msg)


def test_failed_replay_keeps_completed_gameweeks(pipeline_db, tmp_path):
    """The results are saved after every gameweek, not just at the end."""
    pipeline = replace(_pipeline(), transfer_optimizer=FailingOptimizer())

    with pytest.raises(RuntimeError, match="the search broke"):
        replay_season(
            pipeline,
            ReplaySettings(
                gameweek_start=FIRST_GAMEWEEK,
                gameweek_end=LAST_GAMEWEEK,
                tag_prefix="test_replay_partial",
                output_dir=tmp_path,
            ),
        )

    written = json.loads((tmp_path / "test_replay_partial.json").read_text())
    # the first gameweek builds a new squad, so doesn't use the transfer optimizer
    assert [gameweek["gameweek"] for gameweek in written["gameweeks"]] == [
        FIRST_GAMEWEEK
    ]
