from datetime import datetime

import pandas as pd
import pytest

from airsenal.export import risks


class FakeFetcher:
    def __init__(self, scout_risks):
        self.players = {
            i: {
                "first_name": "First",
                "second_name": f"Player {i}",
                "opta_code": f"p{i}",
                **fields,
            }
            for i, fields in enumerate(scout_risks, start=1)
        }

    def get_player_summary_data(self):
        return self.players


RISKS = FakeFetcher(
    [
        {
            "scout_risks": [
                {"property": "loan_ineligible", "gameweek": 19, "notes": "On loan"},
                {"property": "suspension_risk", "gameweek": None, "notes": "4 cards"},
            ]
        },
        {"scout_risks": []},
        {"scout_risks": None},
        # as if the API stopped giving them
        {},
    ]
)


@pytest.fixture
def path(monkeypatch, tmp_path):
    monkeypatch.setattr(risks, "data_file", lambda name: tmp_path / name)
    monkeypatch.setattr(risks, "next_gameweek", lambda **_: 17)
    monkeypatch.setattr(risks, "CURRENT_SEASON", "2627")
    return tmp_path / "player_risks_history_2627.csv"


def test_there_is_a_row_for_each_risk(path):
    risks.save_risks_from_api(datetime(2026, 12, 23, 9), RISKS)
    saved = pd.read_csv(path, dtype={"risk_gameweek": "Int64"})
    assert list(saved.columns) == risks.COLUMNS
    assert saved["player_id"].tolist() == [1, 1]
    assert saved["opta_code"].tolist() == ["p1", "p1"]
    assert saved["player"].unique().tolist() == ["First Player 1"]
    assert saved["property"].tolist() == ["loan_ineligible", "suspension_risk"]
    assert saved["gameweek"].tolist() == [17, 17]
    assert saved["risk_gameweek"][0] == 19
    assert saved["risk_gameweek"].isna().tolist() == [False, True]


def test_each_day_is_added_to_the_same_file(path):
    for day in (22, 23):
        risks.save_risks_from_api(datetime(2026, 12, day, 9), RISKS)
    saved = pd.read_csv(path, parse_dates=["timestamp"])
    assert saved["timestamp"].dt.day.tolist() == [22, 22, 23, 23]


@pytest.mark.parametrize("active", [True, False])
def test_nothing_is_saved_unless_the_season_is_active(monkeypatch, path, active):
    monkeypatch.setattr(risks, "get_fetcher", lambda: RISKS)
    monkeypatch.setattr(risks, "season_is_active", lambda *_: active)
    risks.save_risks()
    assert path.is_file() is active
