"""Tests for plotting a mini-league."""

import pytest

pytest.importorskip("matplotlib")

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt

from airsenal.reporting import plots


class FakeFetcher:
    """A league with two teams, one of which started in gameweek 3."""

    league = {  # noqa: RUF012
        "standings": {
            "results": [
                {"entry": 1, "entry_name": "First"},
                {"entry": 2, "entry_name": "Late"},
            ]
        }
    }

    def get_fpl_league_data(self):
        return self.league

    def get_fpl_team_history_data(self, team_id):
        start = {1: 1, 2: 3}[team_id]
        return {
            "current": [
                {
                    "event": gameweek,
                    "points": 50 + gameweek,
                    "total_points": 50 * gameweek,
                    "rank": 7,
                    "overall_rank": 8,
                }
                for gameweek in range(start, 5)
            ]
        }


def test_teams_can_start_in_different_gameweeks(monkeypatch):
    monkeypatch.setattr(plots, "get_fetcher", FakeFetcher)
    monkeypatch.setattr(plt, "show", lambda: None)
    plt.close("all")
    try:
        plots.plot_standings("points")
        lines = {
            line.get_label(): (list(line.get_xdata()), list(line.get_ydata()))
            for line in plt.gca().get_lines()
        }
    finally:
        plt.close("all")
    assert lines == {
        "First": ([1, 2, 3, 4], [51, 52, 53, 54]),
        "Late": ([3, 4], [53, 54]),
    }


def test_no_league_raises(monkeypatch):
    monkeypatch.setattr(plots, "get_fetcher", FakeFetcher)
    monkeypatch.setattr(FakeFetcher, "league", None)
    with pytest.raises(RuntimeError, match="league data"):
        plots.plot_standings("points")
