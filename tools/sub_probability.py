"""
Measure how often each substitute is used, for the defaults in `SubWeights`.

Picks squads from the predictions made before past gameweeks, and uses the minutes
players went on to get to see which substitutes would have come on. The predicted points
of a substitute already include the chance that they don't play, so their weight is how
often they come on when they do play.

Real squads aren't replaced every week, so each squad is also used for the next two
starting gameweeks (`--step` gameweeks apart), without making any transfers.

This saves predictions to the database, with one tag per starting gameweek, so use a
copy of your database. It takes about 20 seconds per starting gameweek. The results vary
with the gameweeks used, so try more than one `--first-gameweek`.

Example:
    AIRSENAL_DB_FILE=copy.db uv run tools/sub_probability.py --seasons 2425 2526
"""

import argparse
from collections import Counter
from itertools import chain

from sqlalchemy.orm import Session

from airsenal.core.logging import configure_logging, get_logger
from airsenal.db.queries.gameweeks import (
    get_last_complete_gameweek_in_db,
    get_max_gameweek,
)
from airsenal.db.queries.scores import get_playerscores_for_player_gameweek
from airsenal.db.session import session_scope
from airsenal.game.enums import Position
from airsenal.game.season import CURRENT_SEASON
from airsenal.optimization.protocols import SquadRequest
from airsenal.optimization.squad_optimizers import build_squad_optimizer
from airsenal.optimization.squad_optimizers.milp import N_STARTERS
from airsenal.optimization.squad_score import SquadScoringConfig
from airsenal.prediction.predict import predict_points
from airsenal.squad.lineup import substitutes_used
from airsenal.squad.player import SquadPlayer, bench_position
from airsenal.squad.squad import Squad, SubWeights

logger = get_logger(__name__)

# In £0.1m. Used to get a variety of squads.
BUDGETS = (900, 950, 1000, 1050)
# How many starting gameweeks each squad is used for.
N_STARTING_GAMEWEEKS = 3
GOALKEEPER = "GKP"


def count_substitutes(
    squad: Squad, tag: str, gameweek: int, season: str, dbsession: Session
) -> tuple[Counter[str], Counter[str]]:
    """The places on the bench whose player played, and those who came on."""

    def has_played(player: SquadPlayer) -> bool:
        scores = get_playerscores_for_player_gameweek(
            player.player_id, gameweek, season, dbsession=dbsession
        )
        return sum(score.minutes for score in scores) > 0

    squad.optimize_lineup(tag, gameweek)
    predicted = [p.predicted_points[tag][gameweek] for p in squad.players]
    if sum(points > 0 for points in predicted) < N_STARTERS:
        # too many players have no match
        return Counter(), Counter()

    bench = sorted((p for p in squad.players if not p.is_starting), key=bench_position)
    outfield = [p for p in bench if p.position != Position.GKP]
    places = {p.player_id: str(i) for i, p in enumerate(outfield, start=1)}
    used = substitutes_used(squad.players, has_played)
    return (
        Counter(places.get(p.player_id, GOALKEEPER) for p in bench if has_played(p)),
        Counter(places.get(p.player_id, GOALKEEPER) for p in used),
    )


def measure_season(
    first_gameweek: int, n_gameweeks: int, step: int, season: str, dbsession: Session
) -> tuple[Counter[str], Counter[str]]:
    """`count_substitutes` for every squad in a season."""
    played: Counter[str] = Counter()
    used: Counter[str] = Counter()
    squads: list[list[Squad]] = []
    if season == CURRENT_SEASON:
        last_gameweek = (
            get_last_complete_gameweek_in_db(season, dbsession=dbsession) or 0
        )
    else:
        last_gameweek = get_max_gameweek(season=season, dbsession=dbsession)
    for start in range(first_gameweek, last_gameweek - n_gameweeks + 2, step):
        gameweeks = list(range(start, start + n_gameweeks))
        tag = predict_points(gameweeks=gameweeks, season=season, dbsession=dbsession)
        squads.append(
            [
                build_squad_optimizer().optimize(
                    SquadRequest(
                        gameweeks=gameweeks,
                        tag=tag,
                        season=season,
                        scoring=SquadScoringConfig(budget=budget),
                        dbsession=dbsession,
                    )
                )
                for budget in BUDGETS
            ]
        )
        for squad in chain.from_iterable(squads[-N_STARTING_GAMEWEEKS:]):
            for gameweek in gameweeks:
                counts = count_substitutes(squad, tag, gameweek, season, dbsession)
                played += counts[0]
                used += counts[1]
    return played, used


def log_weights(label: str, played: Counter[str], used: Counter[str]) -> None:
    weights = ", ".join(
        f"{place}: {used[place] / played[place]:.3f} ({played[place]} played)"
        for place in sorted(played)
    )
    logger.info("%s  %s", label, weights)


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seasons", nargs="*", default=[CURRENT_SEASON])
    parser.add_argument("--first-gameweek", type=int, default=2)
    parser.add_argument("--n-gameweeks", type=int, default=3)
    parser.add_argument("--step", type=int, default=4)
    args = parser.parse_args()

    all_played: Counter[str] = Counter()
    all_used: Counter[str] = Counter()
    for season in args.seasons:
        with session_scope() as dbsession:
            played, used = measure_season(
                args.first_gameweek, args.n_gameweeks, args.step, season, dbsession
            )
        log_weights(season, played, used)
        all_played += played
        all_used += used
    log_weights("Pooled", all_played, all_used)
    logger.info("The current defaults are %s", SubWeights())


if __name__ == "__main__":
    main()
