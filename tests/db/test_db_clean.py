"""Cleaning only the generated rows, or everything in the database."""

from sqlalchemy import func, select
from typer.testing import CliRunner

from airsenal.apply.chips import suggested_chip
from airsenal.cli.main import app
from airsenal.db.models import (
    Base,
    Fixture,
    OptimizationRun,
    PlayerPrediction,
    Transaction,
    TransferSuggestion,
)
from airsenal.db.session import (
    _db,
    clean_generated_data,
    configure_database,
    get_session,
)
from airsenal.game.enums import Chip
from airsenal.game.season import CURRENT_SEASON
from tests.conftest import session_scope

MY_TEAM = 1
REPLAY_TEAM = -1
GENERATED = (PlayerPrediction, OptimizationRun, TransferSuggestion, Transaction)


def _add_generated_rows(dbsession):
    """A prediction, a run, its suggestion, and one transaction for each of two teams.

    The dummy database is shared across tests, so start from a known state by
    clearing these tables first.
    """
    for model in GENERATED:
        dbsession.execute(model.__table__.delete())
    dbsession.add(
        PlayerPrediction(
            fixture_id=1, predicted_points=5.0, tag="unit-tests", player_id=1
        )
    )
    dbsession.add(
        OptimizationRun(
            timestamp="t",
            season=CURRENT_SEASON,
            fpl_team_id=MY_TEAM,
            gameweek=1,
            chip_played=Chip.BENCH_BOOST,
            is_new_squad=False,
        )
    )
    dbsession.add(
        TransferSuggestion(
            player_id=1,
            in_or_out=1,
            gameweek=1,
            points_gain=2.0,
            timestamp="t",
            season="2526",
            fpl_team_id=MY_TEAM,
        )
    )
    for team in (MY_TEAM, REPLAY_TEAM):
        dbsession.add(
            Transaction(
                player_id=1,
                gameweek=1,
                bought_or_sold=1,
                season="2526",
                time="t",
                tag="unit-tests",
                price=50,
                free_hit=0,
                fpl_team_id=team,
            )
        )
    dbsession.commit()


def _count(dbsession, model, *where):
    return dbsession.scalar(select(func.count()).select_from(model).where(*where)) or 0


def test_clean_deletes_every_generated_row_by_default():
    with session_scope() as dbsession:
        _add_generated_rows(dbsession)
        fixtures_before = _count(dbsession, Fixture)

        deleted = clean_generated_data(dbsession=dbsession)

        assert deleted["player_prediction"] == 1
        assert deleted["optimization_run"] == 1
        assert deleted["transfer_suggestion"] == 1
        assert deleted["transaction"] == 2
        assert _count(dbsession, PlayerPrediction) == 0
        assert _count(dbsession, OptimizationRun) == 0
        assert _count(dbsession, TransferSuggestion) == 0
        assert _count(dbsession, Transaction) == 0
        # the ingested fixtures are left alone
        assert _count(dbsession, Fixture) == fixtures_before


def test_clean_removes_suggested_chip(monkeypatch):
    """Otherwise `apply lineup` could play a chip from before the clean."""
    with session_scope() as dbsession:
        _add_generated_rows(dbsession)
        monkeypatch.setattr("airsenal.apply.chips.get_session", lambda: dbsession)
        assert suggested_chip(1, MY_TEAM) == Chip.BENCH_BOOST

        clean_generated_data(keep_team_id=MY_TEAM, dbsession=dbsession)

        assert suggested_chip(1, MY_TEAM) is None


def test_clean_keeps_one_team_s_transactions():
    with session_scope() as dbsession:
        _add_generated_rows(dbsession)

        deleted = clean_generated_data(keep_team_id=MY_TEAM, dbsession=dbsession)

        # only the other team's transaction is deleted
        assert deleted["transaction"] == 1
        assert _count(dbsession, Transaction) == 1
        assert _count(dbsession, Transaction, Transaction.fpl_team_id == MY_TEAM) == 1
        assert (
            _count(dbsession, Transaction, Transaction.fpl_team_id == REPLAY_TEAM) == 0
        )
        # predictions and suggestions still go in full
        assert _count(dbsession, PlayerPrediction) == 0
        assert _count(dbsession, TransferSuggestion) == 0


def test_clean_reports_zero_on_an_empty_database():
    with session_scope() as dbsession:
        for model in GENERATED:
            dbsession.execute(model.__table__.delete())

        deleted = clean_generated_data(dbsession=dbsession)

        assert deleted == {
            "player_prediction": 0,
            "optimization_run": 0,
            "transfer_suggestion": 0,
            "transaction": 0,
        }


def test_clean_all_deletes_the_ingested_data_too(tmp_path):
    """Every table is emptied, but not removed, so they can all be filled again."""
    # use a separate database, as other tests need the data in the current one
    current_database = _db.connection_string
    configure_database(f"sqlite:///{tmp_path}/clean_all.db")
    try:
        dbsession = get_session()
        _add_generated_rows(dbsession)
        dbsession.add(
            Fixture(
                fixture_id=1,
                gameweek=1,
                home_team="ARS",
                away_team="CHE",
                season="2526",
                tag="unit-tests",
            )
        )
        dbsession.commit()
        assert _count(dbsession, Fixture) == 1

        result = CliRunner().invoke(app, ["db", "clean", "--all", "--yes"])

        assert result.exit_code == 0
        for table in Base.metadata.sorted_tables:
            assert _count(dbsession, table) == 0
    finally:
        configure_database(current_database)
