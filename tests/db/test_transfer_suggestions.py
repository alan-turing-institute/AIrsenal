"""
Getting the transfer suggestions from the latest optimisation run.

This has its own database rather than the shared dummy one, as which run is the latest
depends on every row in the table.
"""

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from airsenal.db.models import Base, OptimizationRun, TransferSuggestion
from airsenal.db.queries.predictions import get_transfer_suggestions

SEASON = "2526"
PAST_SEASON = "2122"


@pytest.fixture
def dbsession():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()


def add_run(
    dbsession, timestamp, fpl_team_id, season=SEASON, gameweek=5, player_ids=(1, 2)
):
    """Add the rows for one optimisation run, which all have the same timestamp."""
    dbsession.add(
        OptimizationRun(
            timestamp=timestamp,
            season=season,
            fpl_team_id=fpl_team_id,
            gameweek=gameweek,
            is_new_squad=False,
        )
    )
    for player_id in player_ids:
        suggestion = TransferSuggestion()
        suggestion.player_id = player_id
        suggestion.in_or_out = 1
        suggestion.gameweek = gameweek
        suggestion.points_gain = 1.0
        suggestion.timestamp = timestamp
        suggestion.season = season
        suggestion.fpl_team_id = fpl_team_id
        suggestion.chip_played = None
        dbsession.add(suggestion)
    dbsession.commit()


def test_suggestions_are_separate_for_each_entry(dbsession):
    """Each entry gets its own latest run, even when another entry's is newer."""
    add_run(dbsession, "2026-08-31 10:00:00.000000", fpl_team_id=111, player_ids=(1,))
    add_run(dbsession, "2026-08-31 10:00:01.000000", fpl_team_id=222, player_ids=(2,))

    for fpl_team_id, expected in ((111, 1), (222, 2)):
        rows = get_transfer_suggestions(
            gameweek=5, season=SEASON, fpl_team_id=fpl_team_id, dbsession=dbsession
        )
        assert [row.player_id for row in rows] == [expected]


def test_suggestions_are_separate_for_each_season(dbsession):
    """
    Suggestions for the current season can still be found after replaying a past one.

    A replay saves suggestions for every gameweek with the time it was run, so they
    are usually the newest in the table.
    """
    add_run(dbsession, "2026-08-31 10:00:00.000000", fpl_team_id=111)
    add_run(
        dbsession,
        "2026-08-31 11:00:00.000000",
        fpl_team_id=-1,
        season=PAST_SEASON,
        gameweek=20,
    )

    rows = get_transfer_suggestions(
        gameweek=5, season=SEASON, fpl_team_id=111, dbsession=dbsession
    )
    assert [row.player_id for row in rows] == [1, 2]


def test_only_latest_suggestions_are_used(
    dbsession,
):
    """
    Only suggestions from the latest run are used, for any gameweek.

    If the latest plan doesn't include a gameweek, transfers from an older plan should
    not be used instead.
    """
    add_run(dbsession, "2026-08-31 10:00:00.000000", fpl_team_id=111, gameweek=5)
    add_run(dbsession, "2026-08-31 12:00:00.000000", fpl_team_id=111, gameweek=6)

    assert (
        get_transfer_suggestions(
            gameweek=5, season=SEASON, fpl_team_id=111, dbsession=dbsession
        )
        == []
    )
    assert (
        len(
            get_transfer_suggestions(
                gameweek=6, season=SEASON, fpl_team_id=111, dbsession=dbsession
            )
        )
        == 2
    )


def test_no_suggestions_returns_empty_list(dbsession):
    assert (
        get_transfer_suggestions(
            gameweek=5, season=SEASON, fpl_team_id=111, dbsession=dbsession
        )
        == []
    )


def test_latest_run_without_transfers_returns_empty_list(dbsession):
    """An older run's transfers are not used if the latest run suggests none."""
    add_run(dbsession, "2026-08-31 10:00:00.000000", fpl_team_id=111)
    add_run(dbsession, "2026-08-31 12:00:00.000000", fpl_team_id=111, player_ids=())

    assert (
        get_transfer_suggestions(
            gameweek=5, season=SEASON, fpl_team_id=111, dbsession=dbsession
        )
        == []
    )
