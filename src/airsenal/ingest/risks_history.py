"""
Reading the daily player risks history.

`export/risks.py` on the `main` branch adds a row per player risk per day to
`player_risks_history_{season}.csv`, as the FPL API removes risks after the gameweek.
"""

from functools import lru_cache
from pathlib import Path

import pandas as pd

from airsenal.game.season import season_str_to_year
from airsenal.ingest.daily_history import load_daily_history

# The season when the daily `airsenal dump risks` job started, in gameweek 17.
RISKS_HISTORY_FIRST_SEASON = "2627"


def _read_history_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["timestamp"])


@lru_cache(maxsize=4)
def load_risks_history(season: str) -> pd.DataFrame | None:
    """The daily player risks for a season, or None if there are none."""
    if season_str_to_year(season) < season_str_to_year(RISKS_HISTORY_FIRST_SEASON):
        return None
    return load_daily_history("player_risks_history", season, _read_history_csv)


def last_risks_before_deadlines(history: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """
    The risks for each gameweek, from the last day they were saved before its deadline.

    Only has the gameweeks that risks were saved in the run-up to. Risks without a
    gameweek (being one yellow card from a suspension) are left out.
    """
    risks = {}
    for gameweek, saved in history.groupby("gameweek"):
        last = saved[saved["timestamp"] == saved["timestamp"].max()]
        risks[int(str(gameweek))] = last[last["risk_gameweek"] == gameweek]
    return risks
