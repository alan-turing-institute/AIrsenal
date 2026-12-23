"""
Tests for the database checks run by `airsenal db check`.

These use a database with some data missing, for the checks to find.
"""

import pytest

from airsenal.db.models import Fixture, Player, PlayerScore, Result, Team
from airsenal.ingest import checks
from airsenal.ingest.checks import (
    fixture_n_assists,
    fixture_n_conceded,
    fixture_n_goals,
    fixture_n_players,
    fixture_player_teams,
    run_all_checks,
    season_n_fixtures,
    season_n_new_teams,
    season_n_teams,
)

SEASON = "2526"


@pytest.fixture
def dbsession(empty_db):
    return empty_db


def add_fixture(dbsession, home_score, away_score, season=SEASON, gameweek=1):
    """Add a fixture with a result but no player scores."""
    fixture = Fixture(
        date="2025-08-16T14:00:00Z",
        gameweek=gameweek,
        home_team="ARS",
        away_team="CHE",
        season=season,
        tag="test",
    )
    dbsession.add(fixture)
    dbsession.flush()
    dbsession.add(
        Result(
            fixture_id=fixture.fixture_id,
            home_score=home_score,
            away_score=away_score,
        )
    )
    dbsession.flush()
    return fixture


def add_score(dbsession, fixture, team, minutes, conceded=0, goals=0, **stats):
    player = Player(name=f"{team}-{minutes}-{conceded}-{goals}")
    dbsession.add(player)
    dbsession.flush()
    result = fixture.result
    dbsession.add(
        PlayerScore(
            player_team=team,
            opponent="CHE" if team == "ARS" else "ARS",
            points=0,
            goals=goals,
            bonus=0,
            conceded=conceded,
            minutes=minutes,
            player_id=player.player_id,
            result_id=result.result_id,
            fixture_id=fixture.fixture_id,
            **{"assists": 0, **stats},
        )
    )
    dbsession.flush()


def test_result_without_player_scores_is_logged(dbsession):
    """
    A fixture with a result but no player scores is logged, and the checks continue.

    This can happen if a database update is interrupted.
    """
    add_fixture(dbsession, home_score=1, away_score=0)
    dbsession.commit()

    # one per team, as neither has a player with 90 minutes to get goals conceded from
    assert fixture_n_conceded([SEASON], dbsession) == 2
    # the goals check also continues
    assert fixture_n_goals([SEASON], dbsession) == 1


def test_goals_conceded_match_result(dbsession):
    fixture = add_fixture(dbsession, home_score=1, away_score=2)
    add_score(dbsession, fixture, "ARS", minutes=90, conceded=2, goals=1)
    add_score(dbsession, fixture, "CHE", minutes=90, conceded=1, goals=2)
    dbsession.commit()

    assert fixture_n_conceded([SEASON], dbsession) == 0


def test_goals_conceded_do_not_match_result(dbsession):
    fixture = add_fixture(dbsession, home_score=1, away_score=2)
    add_score(dbsession, fixture, "ARS", minutes=90, conceded=0, goals=1)
    add_score(dbsession, fixture, "CHE", minutes=90, conceded=0, goals=2)
    dbsession.commit()

    assert fixture_n_conceded([SEASON], dbsession) == 2


def test_team_without_player_with_90_minutes(dbsession):
    """If one team has no player with 90 minutes, the other is still checked."""
    fixture = add_fixture(dbsession, home_score=1, away_score=2)
    add_score(dbsession, fixture, "ARS", minutes=90, conceded=2, goals=1)
    add_score(dbsession, fixture, "CHE", minutes=64, conceded=1, goals=2)
    dbsession.commit()

    # the home team is correct, but the away team can't be checked
    assert fixture_n_conceded([SEASON], dbsession) == 1


def test_fixture_without_result_is_skipped(dbsession):
    fixture = Fixture(
        date="2026-05-16T14:00:00Z",
        gameweek=38,
        home_team="ARS",
        away_team="CHE",
        season=SEASON,
        tag="test",
    )
    dbsession.add(fixture)
    dbsession.commit()

    assert fixture_n_conceded([SEASON], dbsession) == 0


def test_own_goals_count_for_the_other_team(dbsession):
    fixture = add_fixture(dbsession, home_score=2, away_score=0)
    add_score(dbsession, fixture, "ARS", minutes=90, goals=1)
    add_score(dbsession, fixture, "CHE", minutes=90, own_goals=1)
    assert fixture_n_goals([SEASON], dbsession) == 0


def test_goals_do_not_match_result(dbsession):
    """Each team is checked, so this is two errors."""
    fixture = add_fixture(dbsession, home_score=2, away_score=0)
    add_score(dbsession, fixture, "ARS", minutes=90, goals=1)
    add_score(dbsession, fixture, "CHE", minutes=90, goals=1)
    assert fixture_n_goals([SEASON], dbsession) == 2


@pytest.mark.parametrize(
    ("home_assists", "away_assists", "n_errors"),
    [(0, 0, 0), (2, 1, 0), (3, 1, 1), (2, 2, 1), (3, 2, 2)],
)
def test_assists_cannot_be_more_than_goals(
    dbsession, home_assists, away_assists, n_errors
):
    fixture = add_fixture(dbsession, home_score=2, away_score=1)
    add_score(dbsession, fixture, "ARS", minutes=90, assists=home_assists)
    add_score(dbsession, fixture, "CHE", minutes=90, assists=away_assists)
    assert fixture_n_assists([SEASON], dbsession) == n_errors


@pytest.mark.parametrize(
    ("season", "gameweek", "n_players", "valid"),
    [
        ("2526", 1, 10, False),
        ("2526", 1, 11, True),
        ("2526", 1, 16, True),
        ("2526", 1, 17, False),
        # only 3 subs were allowed
        ("2122", 1, 14, True),
        ("2122", 1, 15, False),
        # except after the 2019/20 season restarted
        ("1920", 29, 15, False),
        ("1920", 39, 16, True),
    ],
)
def test_number_of_players(dbsession, season, gameweek, n_players, valid):
    fixture = add_fixture(dbsession, 0, 0, season=season, gameweek=gameweek)
    for team in ("ARS", "CHE"):
        for _ in range(n_players):
            add_score(dbsession, fixture, team, minutes=1)
        # players who weren't used are not counted
        add_score(dbsession, fixture, team, minutes=0)
    assert fixture_n_players([season], dbsession) == (0 if valid else 2)


def test_player_must_play_for_a_team_in_the_fixture(dbsession):
    fixture = add_fixture(dbsession, 0, 0)
    add_score(dbsession, fixture, "ARS", minutes=90)
    assert fixture_player_teams([SEASON], dbsession) == 0
    add_score(dbsession, fixture, "LIV", minutes=90)
    assert fixture_player_teams([SEASON], dbsession) == 1


def add_teams(dbsession, season, names):
    for team_id, name in enumerate(names, start=1):
        dbsession.add(Team(name=name, full_name=name, season=season, team_id=team_id))
    dbsession.flush()


def test_number_of_teams(dbsession):
    add_teams(dbsession, "2425", [f"T{i}" for i in range(20)])
    add_teams(dbsession, "2526", [f"T{i}" for i in range(19)])
    assert season_n_teams(["2425"], dbsession) == 0
    assert season_n_teams(["2425", "2526"], dbsession) == 1


@pytest.mark.parametrize(("n_new", "n_errors"), [(3, 0), (2, 1), (4, 1)])
def test_number_of_new_teams(dbsession, n_new, n_errors):
    add_teams(dbsession, "2425", [f"T{i}" for i in range(20)])
    add_teams(dbsession, "2526", [f"T{i}" for i in range(n_new, 20 + n_new)])
    assert season_n_new_teams(["2425", "2526"], dbsession) == n_errors


@pytest.mark.parametrize(("n_fixtures", "n_errors"), [(380, 0), (379, 1)])
def test_number_of_fixtures(dbsession, n_fixtures, n_errors):
    for _ in range(n_fixtures):
        add_fixture(dbsession, 0, 0)
    assert season_n_fixtures([SEASON], dbsession) == n_errors


def test_every_check_is_run_and_summarised(dbsession, monkeypatch, caplog):
    """An empty season has the wrong number of teams and fixtures."""
    monkeypatch.setattr(checks, "get_session", lambda _dbsession=None: dbsession)
    with caplog.at_level("INFO"):
        run_all_checks([SEASON])
    assert "season_n_teams: FAIL! 1 errors." in caplog.text
    assert "fixture_n_goals: OK!" in caplog.text
    assert "Passed 6 out of 8 tests with 2 errors." in caplog.text
