"""Tests for saving everything from the FPL API at the end of a season."""

import json

from airsenal.export import api_dump
from airsenal.game.season import CURRENT_SEASON


class FakeFetcher:
    def get_current_summary_data(self):
        return {"name": "summary"}

    def get_fixture_data(self):
        return ["fixtures"]

    def get_fpl_team_history_data(self):
        return {"name": "history"}

    def get_fpl_transfer_data(self):
        return ["transfers"]

    def get_fpl_team_data(self, gameweek):
        return {"gameweek": gameweek}


def test_everything_is_saved(monkeypatch, tmp_path):
    made = []
    monkeypatch.setattr(api_dump, "get_fetcher", FakeFetcher)
    monkeypatch.setattr(api_dump, "data_dir", lambda: tmp_path)
    for name in ("make_player_summary", "make_player_details", "make_results"):
        monkeypatch.setattr(
            api_dump, name, lambda season, _name=name: made.append((_name, season))
        )
    monkeypatch.setattr(api_dump, "scrape_transfermarkt", made.append)

    api_dump.dump_api()

    saved = {path.name: json.loads(path.read_text()) for path in tmp_path.iterdir()}
    assert saved == {
        # `make_player_summary` reads this one, so it must be saved first
        f"FPL_{CURRENT_SEASON}.json": {"name": "summary"},
        f"fixture_data_{CURRENT_SEASON}.json": ["fixtures"],
        f"airsenal_history_{CURRENT_SEASON}.json": {"name": "history"},
        f"airsenal_transfer_{CURRENT_SEASON}.json": ["transfers"],
        f"airsenal_gw_{CURRENT_SEASON}.json": [
            {"gameweek": gameweek} for gameweek in range(1, 39)
        ],
    }
    assert made == [
        ("make_player_summary", CURRENT_SEASON),
        ("make_player_details", CURRENT_SEASON),
        ("make_results", CURRENT_SEASON),
        [CURRENT_SEASON],
    ]
