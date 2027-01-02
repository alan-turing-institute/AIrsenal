"""Tests for filling the fixtures and results from the FPL API and the saved files."""

import pytest
from sqlalchemy import select

from airsenal.db.models import Fixture, Result
from airsenal.game.season import CURRENT_SEASON
from airsenal.ingest import fixtures, results
from airsenal.ingest.fixtures import fill_fixtures_from_api, make_fixture_table
from airsenal.ingest.results import fill_results_from_api, make_result_table
from airsenal.ingest.teams import make_team_table

PAST_SEASON = "2425"


def match(gameweek=1, home=1, away=6, finished=False, score=(None, None), **kwargs):
    """A fixture from the API. Teams 1 and 6 are ARS and CHE in this season."""
    return {
        "event": gameweek,
        "kickoff_time": "2026-08-15T14:00:00Z",
        "team_h": home,
        "team_a": away,
        "finished": finished,
        "team_h_score": score[0],
        "team_a_score": score[1],
        **kwargs,
    }


@pytest.fixture
def api_matches(monkeypatch, empty_db):
    """A list of the API's fixtures, for a database with this season's teams."""
    make_team_table([CURRENT_SEASON], dbsession=empty_db)
    matches = []

    class FakeFetcher:
        def get_fixture_data(self):
            return matches

    for module in (fixtures, results):
        monkeypatch.setattr(module, "get_fetcher", FakeFetcher)
    return matches


def saved_fixtures(dbsession):
    return [
        (f.gameweek, f.home_team, f.away_team, f.date)
        for f in dbsession.scalars(select(Fixture)).all()
    ]


def saved_results(dbsession):
    return [
        (r.fixture.home_team, r.home_score, r.away_score)
        for r in dbsession.scalars(select(Result)).all()
    ]


def test_past_season_is_filled_from_files(empty_db):
    """Every match has a result, for the same teams in the same order."""
    make_team_table([PAST_SEASON], dbsession=empty_db)
    make_fixture_table([PAST_SEASON], dbsession=empty_db)
    make_result_table([PAST_SEASON], dbsession=empty_db)

    season = empty_db.scalars(select(Fixture)).all()
    assert len(season) == 380
    assert {f.season for f in season} == {PAST_SEASON}
    assert all(f.result is not None for f in season)
    first = season[0]
    assert (first.gameweek, first.home_team, first.away_team) == (1, "MUN", "FUL")
    assert (first.result.home_score, first.result.away_score) == (1, 0)


def test_rescheduled_match_is_updated(api_matches, empty_db):
    """Matches are often moved, so a second update must not add a second fixture."""
    api_matches.append(match(gameweek=1))
    fill_fixtures_from_api(CURRENT_SEASON, empty_db)
    api_matches[0] = match(gameweek=7, kickoff_time="2026-10-01T19:00:00Z")
    fill_fixtures_from_api(CURRENT_SEASON, empty_db)

    assert saved_fixtures(empty_db) == [(7, "ARS", "CHE", "2026-10-01T19:00:00Z")]


def test_return_match_is_a_different_fixture(api_matches, empty_db):
    api_matches.extend([match(gameweek=1), match(gameweek=20, home=6, away=1)])
    fill_fixtures_from_api(CURRENT_SEASON, empty_db)
    assert [f[:3] for f in saved_fixtures(empty_db)] == [
        (1, "ARS", "CHE"),
        (20, "CHE", "ARS"),
    ]


def test_match_without_a_date_is_saved(api_matches, empty_db):
    """Postponed matches have no gameweek or date until they are rescheduled."""
    api_matches.append(match(gameweek=None, kickoff_time=None))
    fill_fixtures_from_api(CURRENT_SEASON, empty_db)
    assert saved_fixtures(empty_db) == [(None, "ARS", "CHE", None)]


def test_result_is_updated_not_added_again(api_matches, empty_db):
    api_matches.append(match(finished=True, score=(1, 0)))
    fill_fixtures_from_api(CURRENT_SEASON, empty_db)
    fill_results_from_api(1, 38, CURRENT_SEASON, empty_db)
    # the score was corrected
    api_matches[0] = match(finished=True, score=(2, 0))
    fill_results_from_api(1, 38, CURRENT_SEASON, empty_db)

    assert saved_results(empty_db) == [("ARS", 2, 0)]


def test_only_finished_matches_in_the_gameweeks_have_results(api_matches, empty_db):
    api_matches.extend(
        [
            match(gameweek=1, home=1, away=6, finished=True, score=(1, 1)),
            match(gameweek=2, home=2, away=6, finished=True, score=(2, 2)),
            match(gameweek=3, home=3, away=6, finished=True, score=(3, 3)),
            match(gameweek=4, home=4, away=6, finished=True, score=(4, 4)),
            # being played, so has a score that may change
            match(gameweek=3, home=5, away=6, finished=False, score=(5, 5)),
            # postponed
            match(gameweek=None, home=7, away=6),
        ]
    )
    fill_fixtures_from_api(CURRENT_SEASON, empty_db)
    fill_results_from_api(2, 3, CURRENT_SEASON, empty_db)

    assert saved_results(empty_db) == [("AVL", 2, 2), ("BOU", 3, 3)]


def test_result_without_a_fixture_is_skipped(api_matches, empty_db, caplog):
    api_matches.append(match(finished=True, score=(1, 0)))
    fill_results_from_api(1, 38, CURRENT_SEASON, empty_db)
    assert saved_results(empty_db) == []
    assert "Unable to find fixture for ARS vs CHE" in caplog.text


@pytest.mark.parametrize("unknown", [{"home": 99}, {"away": 99}])
def test_result_for_unknown_team_raises(api_matches, empty_db, unknown):
    api_matches.append(match(finished=True, score=(1, 0), **unknown))
    with pytest.raises(ValueError, match="team with id 99"):
        fill_results_from_api(1, 38, CURRENT_SEASON, empty_db)
