"""
Tests for the order of a run, and what it does if something goes wrong.

Each step is replaced by a function that records its name, so nothing is predicted,
optimised or sent to the FPL API. tests/e2e/ has tests that run the steps.
"""

import pytest

from airsenal.game.season import CURRENT_SEASON
from airsenal.pipeline import AIrsenalPipeline, PipelineSettings, StaleDatabase
from airsenal.pipeline import pipeline as pipeline_module
from airsenal.pipeline.pipeline import StaleDatabaseError
from airsenal.remote.errors import RemoteConnectionError

TEAM_ID = 123


class Steps:
    """The steps that were run. Set `results` to change what a step returns."""

    def __init__(self):
        self.ran = []
        self.arguments = {}
        self.results = {
            "check_clean_db": False,
            "fill_database": True,
            "make_transfers": True,
            "confirm": True,
        }

    def step(self, name):
        def run(*args, **kwargs):
            self.ran.append(name)
            self.arguments[name] = (args, kwargs)
            result = self.results.get(name)
            if isinstance(result, Exception):
                raise result
            return result

        return run


@pytest.fixture
def steps(monkeypatch):
    steps = Steps()
    for name in (
        "check_clean_db",
        "fill_database",
        "update_tables",
        "get_top_predicted_points",
        "make_transfers",
        "set_lineup",
        "confirm",
    ):
        monkeypatch.setattr(pipeline_module, name, steps.step(name))
    monkeypatch.setattr(
        pipeline_module, "set_multiprocessing_start_method", lambda: None
    )
    for name in ("predict", "optimize"):
        monkeypatch.setattr(AIrsenalPipeline, name, steps.step(name))
    return steps


def run(**settings):
    AIrsenalPipeline(settings=PipelineSettings(fpl_team_id=TEAM_ID, **settings)).run()


def test_default_run_does_not_apply_transfers(steps):
    run()
    assert steps.ran == [
        "check_clean_db",
        "update_tables",
        "predict",
        "get_top_predicted_points",
        "optimize",
    ]


@pytest.mark.parametrize("skip_confirmation", [True, False])
@pytest.mark.parametrize("applied", [True, False, None])
def test_lineup_is_set_after_transfers(steps, applied, skip_confirmation):
    """It is also set if there are no transfers, or they aren't applied."""
    steps.results["make_transfers"] = applied
    run(apply_transfers=True, skip_confirmation=skip_confirmation)

    assert steps.ran[-3:] == ["optimize", "make_transfers", "set_lineup"]
    for name in ("make_transfers", "set_lineup"):
        assert steps.arguments[name] == ((TEAM_ID,), {"skip_check": skip_confirmation})


def test_past_season_is_never_applied(steps):
    with pytest.raises(RuntimeError, match="Refusing to apply"):
        run(
            apply_transfers=True,
            season="2425",
            gameweek_start=1,
            refresh_database=False,
        )
    assert "make_transfers" not in steps.ran
    assert "set_lineup" not in steps.ran


def test_database_can_be_left_unchanged(steps):
    run(refresh_database=False)
    assert steps.ran[0] == "predict"


@pytest.mark.parametrize("is_new", [True, False])
def test_attributes_are_not_updated_in_new_database(steps, is_new):
    """They have just been filled, and updating them is slow."""
    steps.results["check_clean_db"] = is_new
    run()

    assert ("fill_database" in steps.ran) is is_new
    season, update_attributes, team_id, _session = steps.arguments["update_tables"][0]
    assert (season, team_id) == (CURRENT_SEASON, TEAM_ID)
    assert update_attributes is not is_new


def test_database_that_cannot_be_filled_raises(steps):
    steps.results.update(check_clean_db=True, fill_database=False)
    with pytest.raises(RuntimeError, match="initial db"):
        run()
    assert "predict" not in steps.ran


@pytest.mark.parametrize(
    ("on_stale", "answer", "continues"),
    [
        (StaleDatabase.ASK, True, True),
        (StaleDatabase.ASK, False, False),
        (StaleDatabase.CONTINUE, None, True),
        (StaleDatabase.ABORT, None, False),
    ],
)
def test_failed_update(steps, on_stale, answer, continues):
    steps.results.update(update_tables=RemoteConnectionError("down"), confirm=answer)
    if continues:
        run(on_stale_database=on_stale)
    else:
        with pytest.raises(StaleDatabaseError):
            run(on_stale_database=on_stale)

    assert ("predict" in steps.ran) is continues
    # an automated run must not wait for an answer
    assert ("confirm" in steps.ran) is (on_stale is StaleDatabase.ASK)


@pytest.mark.parametrize(
    ("new_squad", "gameweek", "entry_start", "expected"),
    [
        (None, 1, 1, True),
        (None, 5, 5, True),
        (None, 5, 2, False),
        # set by the user
        (True, 5, 2, True),
        (False, 1, 1, False),
    ],
)
def test_new_squad_only_if_entry_has_not_started(
    monkeypatch, new_squad, gameweek, entry_start, expected
):
    monkeypatch.setattr(
        pipeline_module, "get_entry_start_gameweek", lambda *_: entry_start
    )
    pipeline = AIrsenalPipeline(settings=PipelineSettings(new_squad=new_squad))
    assert pipeline._is_new_squad(TEAM_ID, [gameweek, gameweek + 1]) is expected
