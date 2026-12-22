"""Commands for creating and updating the AIrsenal database."""

from typing import Annotated

import typer

from airsenal.cli import options
from airsenal.core import env
from airsenal.core.console import console
from airsenal.db.session import clean_database, clean_generated_data
from airsenal.game.season import CURRENT_SEASON
from airsenal.ingest.checks import run_all_checks
from airsenal.ingest.init_db import create_database
from airsenal.ingest.update import update_database
from airsenal.pipeline.settings import DEFAULT_N_PREVIOUS_SEASONS

app = typer.Typer(no_args_is_help=True, help="Create and update the AIrsenal database.")


@app.command()
def create(
    fpl_team_id: options.FplTeamId = None,
    clean: options.Clean = False,
    n_previous_seasons: options.NPreviousSeasons = DEFAULT_N_PREVIOUS_SEASONS,
    current_season: options.CurrentSeason = True,
) -> None:
    """Create the AIrsenal database."""
    create_database(
        fpl_team_id=fpl_team_id,
        clean=clean,
        n_previous_seasons=n_previous_seasons,
        include_current_season=current_season,
    )


@app.command()
def update(
    attributes: Annotated[bool, typer.Option(help="Update player attributes.")] = True,
    fpl_team_id: options.FplTeamId = None,
) -> None:
    """Update the AIrsenal database from current FPL data."""
    # No --season: the FPL API only serves the current one.
    update_database(
        season=CURRENT_SEASON, attributes=attributes, fpl_team_id=fpl_team_id
    )


@app.command()
def clean(
    my_transactions: Annotated[
        bool,
        typer.Option(
            "--my-transactions",
            help=(
                "Also delete your own team's transactions, not just other "
                "teams'. 'airsenal db update' re-records the current season "
                "from the FPL API."
            ),
        ),
    ] = False,
    everything: Annotated[
        bool,
        typer.Option(
            "--all",
            help=(
                "Delete everything, including the FPL data. Use 'airsenal db "
                "create' to fill the database again."
            ),
        ),
    ] = False,
    yes: options.Yes = False,
) -> None:
    """
    Delete AIrsenal's generated rows, keeping the ingested FPL data.

    Clears the predictions, optimization runs and transfer suggestions so a
    replay or a fresh prediction run starts from a clean slate, without
    re-ingesting teams, fixtures, results, players, attributes and scores.
    Transactions for teams other than your default ($FPL_TEAM_ID) go too, which
    clears the dummy teams a replay leaves behind. Pass --my-transactions to
    delete your own team's transactions as well, or set no default team to
    delete every transaction.

    Pass --all to delete everything, including the ingested FPL data.
    """
    if everything:
        if not yes:
            typer.confirm(
                "This deletes everything in the database, including the FPL data. "
                "Continue?",
                abort=True,
            )
        clean_database()
        console.print(
            "Deleted everything. Use 'airsenal db create' to fill the database again."
        )
        return

    keep_team_id = None if my_transactions else env.FPL_TEAM_ID

    if not yes:
        if keep_team_id is not None:
            scope = f"and the transactions of every team but {keep_team_id}"
        else:
            scope = "and every transaction"
        typer.confirm(
            "This deletes all predictions, optimization runs, transfer suggestions, "
            f"{scope}. Continue?",
            abort=True,
        )

    deleted = clean_generated_data(keep_team_id=keep_team_id)
    for table, count in deleted.items():
        console.print(f"Deleted {count} rows from {table}.")


@app.command()
def check() -> None:
    """Run database data-sanity checks."""
    run_all_checks()
