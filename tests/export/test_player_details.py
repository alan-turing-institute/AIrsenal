"""Tests for saving every player's matches at the end of a season."""

import json

import pytest

from airsenal.export import player_details
from airsenal.game.season import CURRENT_SEASON


class FakeFetcher:
    """One player, who has a double gameweek and then moves from ARS to LIV."""

    def get_player_summary_data(self):
        return {7: {"opta_code": "p7"}}

    def get_event_data(self):
        return {1: {}, 2: {}, 3: {}}

    def get_current_team_data(self):
        names = {1: "ARS", 2: "CHE", 3: "LIV"}
        return {i: {"id": i, "short_name": name} for i, name in names.items()}

    def get_fixture_data(self):
        return [
            {"id": 10, "team_h": 1, "team_a": 2},
            {"id": 11, "team_h": 2, "team_a": 1},
            {"id": 12, "team_h": 3, "team_a": 2},
        ]

    def get_gameweek_data_for_player(self, player_id, gameweek):
        assert player_id == 7
        fixtures = {1: [10, 11], 2: [], 3: [12]}[gameweek]
        return [
            {
                "element": 7,
                "fixture": fixture,
                "opponent_team": 2,
                "round": gameweek,
                "total_points": fixture,
                "goals_scored": 1,
                "goals_conceded": 0,
                "minutes": 90,
                "kickoff_time": "2026-01-03T15:00:00Z",
                "modified": False,
                "team_h_score": 1,
                "team_a_score": 0,
                "was_home": True,
            }
            for fixture in fixtures
        ]


def test_every_match_is_saved(monkeypatch, tmp_path):
    monkeypatch.setattr(player_details, "get_fetcher", FakeFetcher)
    monkeypatch.setattr(player_details, "SAVE_FILE", str(tmp_path / "{}.json"))

    player_details.make_player_details()

    saved = json.loads((tmp_path / f"{CURRENT_SEASON}.json").read_text())
    assert [
        (m["gameweek"], m["played_for"], m["opponent"], m["points"])
        for m in saved["p7"]
    ] == [(1, "ARS", "CHE", 10), (1, "ARS", "CHE", 11), (3, "LIV", "CHE", 12)]
    # these are the names `fill_playerscores_from_json` uses
    assert set(saved["p7"][0]) == {
        "gameweek",
        "points",
        "goals",
        "conceded",
        "opponent",
        "minutes",
        "kickoff_time",
        "played_for",
    }


def test_past_season_raises():
    """The API only has the current season."""
    with pytest.raises(ValueError, match="current season"):
        player_details.make_player_details("2021")


def test_opponent_not_in_fixture_raises():
    with pytest.raises(KeyError, match="Opponent 3 not found"):
        player_details.get_played_for(
            {"fixture": 10, "opponent_team": 3}, {10: {"team_h": 1, "team_a": 2}}
        )
