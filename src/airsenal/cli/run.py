"""Commands for running the full AIrsenal pipeline."""

from typing import Annotated

import typer

from airsenal.cli import options
from airsenal.cli._components import build_pipeline
from airsenal.cli._option_groups import (
    PredictionOptions,
    TransferOptions,
    expand_option_groups,
)
from airsenal.pipeline import DatabaseSettings, PipelineSettings
from airsenal.pipeline.settings import (
    DEFAULT_N_GAMEWEEKS,
    DEFAULT_N_PREVIOUS_SEASONS,
    StaleDatabase,
)

RefreshDatabase = Annotated[
    bool,
    typer.Option(
        help=(
            "Fetch new data before predicting. Off, the run works from what the "
            "database already holds - re-optimise without re-fetching."
        ),
        rich_help_panel=options.DATABASE,
    ),
]

OnStale = Annotated[
    StaleDatabase,
    typer.Option(
        help=(
            "What to do if the database could not be brought up to date. "
            "'abort' is the one for an unattended run."
        ),
        rich_help_panel=options.DATABASE,
    ),
]

ApplyTransfers = Annotated[
    bool,
    typer.Option(
        help="Apply the suggested transfers and lineup through the FPL API.",
        rich_help_panel=options.OUTPUT,
    ),
]


@expand_option_groups
def run(
    *,
    fpl_team_id: options.FplTeamId = None,
    n_gameweeks: options.NGameweeks = DEFAULT_N_GAMEWEEKS,
    gameweek_start: options.GameweekStart = None,
    # --- database ---
    clean: options.Clean = False,
    n_previous_seasons: options.NPreviousSeasons = DEFAULT_N_PREVIOUS_SEASONS,
    current_season: options.CurrentSeason = True,
    refresh_database: RefreshDatabase = True,
    on_stale: OnStale = StaleDatabase.ASK,
    prediction: PredictionOptions,
    transfers: TransferOptions,
    # --- output ---
    apply_transfers: ApplyTransfers = False,
    yes: options.Yes = False,
) -> None:
    """Run the full AIrsenal pipeline."""
    build_pipeline(
        PipelineSettings(
            fpl_team_id=fpl_team_id,
            n_gameweeks=n_gameweeks,
            gameweek_start=gameweek_start,
            database=DatabaseSettings(
                clean=clean,
                n_previous_seasons=n_previous_seasons,
                include_current_season=current_season,
            ),
            refresh_database=refresh_database,
            on_stale_database=on_stale,
            apply_transfers=apply_transfers,
            skip_confirmation=yes,
        ),
        prediction,
        transfers,
    ).run()
