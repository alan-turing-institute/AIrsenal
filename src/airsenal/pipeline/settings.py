"""Settings for a pipeline run, other than which models and algorithms to use."""

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from airsenal.game.season import (
    CURRENT_SEASON,
    get_past_seasons,
)
from airsenal.optimization.moves import ChipGameweeks

# Default number of gameweeks to look ahead.
DEFAULT_N_GAMEWEEKS = 3

# Default number of past seasons to include when creating a database.
DEFAULT_N_PREVIOUS_SEASONS = 3


class StaleDatabase(Enum):
    """What to do when the database could not be brought up to date."""

    ASK = "ask"
    CONTINUE = "continue"
    ABORT = "abort"


@dataclass(frozen=True)
class DatabaseSettings:
    """Which seasons the database is built from, and whether to rebuild it."""

    clean: bool = False
    n_previous_seasons: int = DEFAULT_N_PREVIOUS_SEASONS
    include_current_season: bool = True

    def seasons(self) -> list[str]:
        """The seasons to fill a fresh database with."""
        past = get_past_seasons(self.n_previous_seasons)
        return [CURRENT_SEASON, *past] if self.include_current_season else past


@dataclass(frozen=True)
class PipelineSettings:
    """What a run should do, e.g. which gameweeks to optimise."""

    fpl_team_id: int | None = None
    n_gameweeks: int = DEFAULT_N_GAMEWEEKS
    season: str = CURRENT_SEASON
    # Where the window starts. None means the next gameweek (current season only).
    gameweek_start: int | None = None
    # Where it ends, inclusive. Overrides n_gameweeks when set.
    gameweek_end: int | None = None
    chips: ChipGameweeks = field(default_factory=ChipGameweeks)
    database: DatabaseSettings = field(default_factory=DatabaseSettings)
    # Whether to create and update the database before predicting.
    refresh_database: bool = True
    on_stale_database: StaleDatabase = StaleDatabase.ASK
    # Whether to build a squad from scratch rather than optimise transfers. If None,
    # check whether the API says the entry has started yet.
    new_squad: bool | None = None
    # How many free transfers to start from, or None to use the API's number.
    n_free_transfers: int | None = None
    # Whether to exclude players predicted to score zero points when building a new
    # squad, to reduce the size of the search.
    remove_zero_points_players: bool = True
    # Where to dump every plan the transfer search considered, for debugging.
    save_plans: Path | None = None
    apply_transfers: bool = False
    # Whether to apply without the interactive prompt, for an unattended run.
    skip_confirmation: bool = False
