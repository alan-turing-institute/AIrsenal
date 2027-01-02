"""
Tune the settings of the weighted minutes model.

This compares values of one setting in `WeightedMinutesConfig`, leaving the others at
their defaults. They are scored with `prediction.evaluation.backtest_minutes_model`: for
some gameweeks, fit to the matches before it and score the predicted minutes for the
next `--horizon` gameweeks.

The scores are the RMSE of the expected minutes, and the Brier score for the chances of
playing 0, 1-59, 60-79 or 80+ minutes. Lower is better for both. They can disagree about
the best value, and differences between seasons show how much to trust it.

Example:
    uv run tools/tune_minutes_model.py recency 0.75 0.8 0.85 0.9 --seasons 2425 2526
"""

import argparse
import csv
from dataclasses import fields, replace
from pathlib import Path

from airsenal.core.console import track
from airsenal.core.logging import configure_logging, get_logger
from airsenal.db.queries.gameweeks import get_max_gameweek
from airsenal.db.session import session_scope
from airsenal.game.season import CURRENT_SEASON
from airsenal.prediction.evaluation import MinutesScore, backtest_minutes_model
from airsenal.prediction.minutes_models import (
    WeightedMinutesConfig,
    WeightedMinutesModel,
)

logger = get_logger(__name__)

SETTINGS: dict[str, type[int] | type[float]] = {
    field.name: int if isinstance(field.default, int) else float
    for field in fields(WeightedMinutesConfig)
}


def evaluate_config(
    config: WeightedMinutesConfig,
    season: str,
    horizon: int,
    first_gameweek: int = 1,
    last_gameweek: int | None = None,
    step: int = 4,
) -> MinutesScore:
    """Backtest one config, starting from every `step`th gameweek of a season."""
    with session_scope() as dbsession:
        max_gameweek = get_max_gameweek(season=season, dbsession=dbsession)
        if last_gameweek is not None:
            max_gameweek = min(last_gameweek, max_gameweek)
        return backtest_minutes_model(
            lambda: WeightedMinutesModel(config),
            season=season,
            dbsession=dbsession,
            gameweeks=range(first_gameweek, max_gameweek - horizon + 2, step),
            horizon=horizon,
        )


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("setting", choices=SETTINGS)
    parser.add_argument("values", type=float, nargs="+")
    parser.add_argument("--seasons", nargs="*", default=[CURRENT_SEASON])
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--first-gameweek", type=int, default=1)
    parser.add_argument("--last-gameweek", type=int, default=None)
    parser.add_argument("--step", type=int, default=4)
    parser.add_argument("--out-csv", type=Path, default=None)
    args = parser.parse_args()

    default = WeightedMinutesConfig()
    rows: list[dict[str, float | int]] = []
    for number in track(args.values, description=f"{args.setting}:"):
        value = SETTINGS[args.setting](number)
        scores = {
            season: evaluate_config(
                replace(default, **{args.setting: value}),
                season=season,
                horizon=args.horizon,
                first_gameweek=args.first_gameweek,
                last_gameweek=args.last_gameweek,
                step=args.step,
            )
            for season in args.seasons
        }
        pooled = sum(scores.values(), MinutesScore())
        row: dict[str, float | int] = {
            args.setting: value,
            "brier": pooled.brier_score,
            "rmse": pooled.root_mean_squared_error,
            "band_accuracy": pooled.band_accuracy,
            "n_performances": pooled.n_observations,
        }
        for season, score in scores.items():
            row[f"brier_{season}"] = score.brier_score
            row[f"rmse_{season}"] = score.root_mean_squared_error
        rows.append(row)
        logger.info(
            "%s=%s  RMSE %.3f minutes, Brier %.5f, band accuracy %.4f",
            args.setting,
            value,
            pooled.root_mean_squared_error,
            pooled.brier_score,
            pooled.band_accuracy,
        )

    logger.info(
        "Best %s: %s by RMSE, %s by Brier score; shipped default is %s",
        args.setting,
        *(min(rows, key=lambda r: r[name])[args.setting] for name in ("rmse", "brier")),
        getattr(default, args.setting),
    )
    out = args.out_csv or Path(
        f"tune_minutes_{args.setting}_{'_'.join(args.seasons)}.csv"
    )
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Wrote %s", out)


if __name__ == "__main__":
    main()
