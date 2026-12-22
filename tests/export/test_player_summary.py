"""Tests for creating the player summary files from a season's FPL data."""

import json

from airsenal.export import player_summary
from airsenal.export.player_summary import opta_code


def test_opta_code_from_api():
    assert opta_code({"code": 1, "opta_code": "man2"}) == "man2"


def test_opta_code_from_code():
    """Before 24/25 there is no `opta_code`, but we can create it from `code`."""
    assert opta_code({"code": 451340}) == "p451340"


def test_player_summary_is_saved(monkeypatch, tmp_path):
    """The team and position are saved with their names, rather than ids."""
    monkeypatch.setattr(player_summary, "INPUT_FILE", str(tmp_path / "FPL_{}.json"))
    monkeypatch.setattr(player_summary, "SAVE_FILE", str(tmp_path / "summary_{}.json"))
    stats = dict.fromkeys(player_summary.keys_to_extract, 0)
    player = {
        **stats,
        "first_name": "Bob",
        "second_name": "Smith",
        "code": 7,
        "team": 2,
        "element_type": 3,
        "goals_scored": 5,
        "now_cost": 55,
    }
    data = {
        "teams": [{"id": 1, "short_name": "ARS"}, {"id": 2, "short_name": "CHE"}],
        "element_types": [{"id": 3, "singular_name_short": "MID"}],
        "elements": [player],
    }
    (tmp_path / "FPL_2526.json").write_text(json.dumps(data))

    player_summary.make_player_summary("2526")

    (saved,) = json.loads((tmp_path / "summary_2526.json").read_text())
    assert saved["name"] == "Bob Smith"
    assert saved["opta_code"] == "p7"
    assert (saved["team"], saved["position"]) == ("CHE", "MID")
    assert (saved["goals"], saved["cost"]) == (5, 55)
