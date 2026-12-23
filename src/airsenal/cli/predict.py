"""Commands for predicting player scores."""

from airsenal.cli import options
from airsenal.cli._components import build_pipeline
from airsenal.cli._option_groups import PredictionOptions, expand_option_groups
from airsenal.db.session import session_scope
from airsenal.game.season import CURRENT_SEASON
from airsenal.pipeline import PipelineSettings
from airsenal.pipeline.settings import DEFAULT_N_GAMEWEEKS
from airsenal.reporting.top_players import get_top_predicted_points


@expand_option_groups
def predict(
    *,
    n_gameweeks: options.OptionalNGameweeks = None,
    gameweek_start: options.GameweekStart = None,
    gameweek_end: options.GameweekEnd = None,
    season: options.Season = CURRENT_SEASON,
    prediction: PredictionOptions,
) -> None:
    """Predict player scores for a gameweek range."""
    pipeline = build_pipeline(
        PipelineSettings(
            season=season,
            n_gameweeks=n_gameweeks or DEFAULT_N_GAMEWEEKS,
            gameweek_start=gameweek_start,
            gameweek_end=gameweek_end,
            refresh_database=False,
        ),
        prediction,
    )
    with session_scope() as session:
        session.expire_on_commit = False
        gameweeks = pipeline.gameweeks(session)
        tag = pipeline.predict(gameweeks, session)
        get_top_predicted_points(
            gameweeks=gameweeks,
            tag=tag,
            season=season,
            per_position=True,
            n_players=5,
            dbsession=session,
        )
