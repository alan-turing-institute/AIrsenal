"""
Appending today's player risks to the packaged season CSV.

These are the FPL API's `scout_risks`: players who won't be able to play in a coming
gameweek, or are a yellow card away from a suspension. The API removes them once the
gameweek has passed, so they can't be collected later. Run daily by the `attributes`
GitHub Actions workflow while a season is active.
"""

import csv
from datetime import datetime

from airsenal.core.data_files import data_file
from airsenal.core.logging import get_logger
from airsenal.db.queries.gameweeks import next_gameweek
from airsenal.export.attributes import season_is_active
from airsenal.game.season import CURRENT_SEASON
from airsenal.remote.fpl_api import FPLDataFetcher, get_fetcher

logger = get_logger(__name__)

COLUMNS = [
    "timestamp",
    "season",
    # the next gameweek when this was saved
    "gameweek",
    "player_id",
    "opta_code",
    "player",
    "property",
    # the gameweek the player might miss, blank if the API doesn't give one
    "risk_gameweek",
]


def save_risks_from_api(now: datetime, fetcher: FPLDataFetcher) -> None:
    """Append the player risks in the API to the current season's CSV."""
    gameweek = next_gameweek(fetcher=fetcher)
    rows = [
        [
            now.isoformat(),
            CURRENT_SEASON,
            gameweek,
            player_api_id,
            player["opta_code"],
            f"{player['first_name']} {player['second_name']}",
            risk["property"],
            risk.get("gameweek"),
        ]
        for player_api_id, player in fetcher.get_player_summary_data().items()
        for risk in player.get("scout_risks") or []
    ]

    file_path = data_file(f"player_risks_history_{CURRENT_SEASON}.csv")
    is_new = not file_path.is_file()
    with open(file_path, "a", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        if is_new:
            writer.writerow(COLUMNS)
        writer.writerows(rows)
    logger.info("Saved %s player risks", len(rows))


def save_risks() -> None:
    """Append today's player risks to the packaged season CSV."""
    now = datetime.now()
    fetcher = get_fetcher()

    if not season_is_active(now, fetcher):
        logger.info("Season is not active - not saving risks")
        return

    save_risks_from_api(now, fetcher)
