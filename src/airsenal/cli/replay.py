"""Commands for replaying historical seasons."""

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import typer

from airsenal.cli import options
from airsenal.cli._components import build_pipeline
from airsenal.cli._option_groups import (
    PredictionOptions,
    TransferOptions,
    expand_option_groups,
)
from airsenal.pipeline import PipelineSettings, ReplaySettings, run_replays
from airsenal.pipeline.settings import DEFAULT_N_GAMEWEEKS

OutputDir = Annotated[
    Path | None,
    typer.Option(
        help="Directory to write results to. Defaults to the current directory.",
        rich_help_panel=options.OUTPUT,
    ),
]

TagPrefix = Annotated[
    str,
    typer.Option(
        help="Prefix for the result tag and filename. Defaults to a timestamped one.",
        rich_help_panel=options.OUTPUT,
    ),
]


@dataclass(frozen=True, kw_only=True)
class ReplayTransferOptions(TransferOptions):
    """Replays don't play chips by default, so their results can be compared."""

    chip_heuristic: options.ChipHeuristic = False


@expand_option_groups
def replay(
    *,
    season: options.Season,
    gameweek_start: Annotated[
        int, typer.Option(min=1, help="First gameweek to replay.")
    ] = 1,
    gameweek_end: Annotated[
        int | None, typer.Option(help="Last gameweek to replay.")
    ] = None,
    n_gameweeks: options.NGameweeks = DEFAULT_N_GAMEWEEKS,
    fpl_team_id: options.FplTeamId = None,
    resume: Annotated[
        bool, typer.Option(help="Resume an existing replay team.")
    ] = False,
    loop: Annotated[
        int, typer.Option(help="Replay count; -1 repeats indefinitely.")
    ] = 1,
    prediction: PredictionOptions,
    transfers: ReplayTransferOptions,
    output_dir: OutputDir = None,
    tag_prefix: TagPrefix = "",
) -> None:
    """Replay a historical FPL season."""
    run_replays(
        build_pipeline(
            PipelineSettings(
                fpl_team_id=fpl_team_id,
                n_gameweeks=n_gameweeks,
                season=season,
                # replay never touches the real entry or the live API
                refresh_database=False,
                apply_transfers=False,
            ),
            prediction,
            transfers,
        ),
        ReplaySettings(
            gameweek_start=gameweek_start,
            gameweek_end=gameweek_end,
            tag_prefix=tag_prefix,
            loop=loop,
            resume=resume,
            output_dir=output_dir,
        ),
    )
