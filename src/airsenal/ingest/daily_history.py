"""
Finding the files of what the FPL API said each day, saved by a daily GitHub workflow.

There is a file per season for the player attributes and one for the player risks, which
are read by `ingest/attributes_history.py` and `ingest/risks_history.py`.
"""

import tempfile
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from airsenal.core.data_files import data_file
from airsenal.core.logging import get_logger
from airsenal.game.season import CURRENT_SEASON
from airsenal.remote.download import download_with_resume
from airsenal.remote.errors import RemoteError

logger = get_logger(__name__)

_HISTORY_URL = (
    "https://raw.githubusercontent.com/alan-turing-institute/AIrsenal/refs/"
    "heads/main/src/airsenal/data/{file_name}"
)

ReadCsv = Callable[[Path], pd.DataFrame]


def _load_packaged(file_name: str, read_csv: ReadCsv) -> pd.DataFrame | None:
    path = data_file(file_name)
    if not path.is_file():
        logger.info("No packaged history at %s", path)
        return None
    return read_csv(path)


def _load_downloaded(file_name: str, read_csv: ReadCsv) -> pd.DataFrame | None:
    url = _HISTORY_URL.format(file_name=file_name)
    try:
        with tempfile.TemporaryDirectory(prefix="airsenal_history_") as tmpdir:
            tmp_csv = Path(tmpdir) / file_name
            download_with_resume(url=url, dest=tmp_csv)
            return read_csv(tmp_csv)
    except RemoteError:
        logger.info("Not found at %s", url)
        return None


def load_daily_history(
    name: str, season: str, read_csv: ReadCsv
) -> pd.DataFrame | None:
    """
    The daily history called `name` for a season, or None if it can't be found.

    For past seasons this uses the packaged file if there is one, and otherwise
    downloads it. The current season's file is updated every day, so this tries to
    download the latest version first, and uses the packaged one if that fails.
    """
    file_name = f"{name}_{season}.csv"
    logger.info("Loading %s", file_name)
    sources = (
        (_load_downloaded, _load_packaged)
        if season == CURRENT_SEASON
        else (_load_packaged, _load_downloaded)
    )
    for source in sources:
        history = source(file_name, read_csv)
        if history is not None:
            return history
    logger.warning("Could not load %s from any known location", file_name)
    return None
