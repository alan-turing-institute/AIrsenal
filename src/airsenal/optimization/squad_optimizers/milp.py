"""
A `SquadOptimizer` that finds the best possible squad, using integer programming.

A squad and its lineups are written as a list of yes/no variables, such as "this player
is owned" or "this player is captain in gameweek 5". The squad's score is a weighted sum
of the variables, and each FPL rule is a limit on a weighted sum of them. HiGHS (from
`scipy.optimize.milp`) then finds the values with the highest score, and proves that no
other squad scores more.

The score must be the same as `get_discounted_squad_score`, so any change to how squads
are scored must be made here too.
"""

import copy
import warnings
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, OptimizeResult, milp
from scipy.sparse import coo_array

from airsenal.core.logging import get_logger
from airsenal.db.models import Player
from airsenal.db.queries.players import list_players
from airsenal.db.queries.predictions import get_predicted_points_for_player
from airsenal.game.enums import Position
from airsenal.game.scoring import MAX_PLAYERS_PER_CLUB
from airsenal.optimization.protocols import SquadRequest
from airsenal.optimization.squad_score import get_discount_factor
from airsenal.squad.player import CandidateCache, SquadPlayer
from airsenal.squad.squad import TOTAL_PER_POSITION, Squad

logger = get_logger(__name__)

N_STARTERS = 11

# (fewest, most) starters in each position. With eleven starters, these allow the same
# lineups as `squad.lineup.FORMATIONS`.
STARTERS_PER_POSITION = {
    Position.GKP: (1, 1),
    Position.DEF: (3, 5),
    Position.MID: (2, 5),
    Position.FWD: (1, 3),
}

# `status` of a `milp` result
SOLVED = 0
OUT_OF_TIME = 1


@dataclass(frozen=True)
class MILPConfig:
    # Seconds before using the best squad found so far. Most squads take a few seconds.
    time_limit: float = 60
    # Stop when the squad is proven to be within this fraction of the best score.
    relative_gap: float = 1e-6


class _YesNoProgram:
    """Yes/no variables, what each is worth, and the limits on them."""

    def __init__(self) -> None:
        self._values: list[float] = []
        self._limits: list[tuple[dict[int, float], float, float]] = []

    def add_variable(self, value: float = 0.0) -> int:
        """Add a variable that scores `value` if it is yes, and return its index."""
        self._values.append(value)
        return len(self._values) - 1

    def limit(self, terms: dict[int, float], lower: float, upper: float) -> None:
        """
        Require `lower <= sum(coefficient * variable) <= upper`.

        Args:
            terms: Each variable's coefficient, by the variable's index.
        """
        self._limits.append((terms, lower, upper))

    def solve(self, config: MILPConfig) -> OptimizeResult:
        """Find the values (0 or 1) of the variables with the highest total score."""
        # one row per limit and one column per variable
        rows, columns, coefficients = zip(
            *(
                (row, column, coefficient)
                for row, (terms, _, _) in enumerate(self._limits)
                for column, coefficient in terms.items()
            ),
            strict=True,
        )
        n_variables = len(self._values)
        matrix = coo_array(
            (coefficients, (rows, columns)), shape=(len(self._limits), n_variables)
        )
        options = {
            "time_limit": config.time_limit,
            "mip_rel_gap": config.relative_gap,
            # With more threads, HiGHS keeps a thread pool for the life of the process.
            # A process forked after that, such as a transfer search worker, would wait
            # forever for threads it doesn't have.
            "threads": 1,
        }
        with warnings.catch_warnings():
            # milp passes "threads" to HiGHS, but warns that it doesn't recognise it
            warnings.filterwarnings("ignore", message="Unrecognized options detected")
            return milp(
                -np.array(self._values),  # milp finds the minimum
                integrality=np.ones(n_variables, dtype=int),
                bounds=Bounds(0, 1),
                constraints=LinearConstraint(
                    matrix.tocsr(),
                    [lower for _, lower, _ in self._limits],
                    [upper for _, _, upper in self._limits],
                ),
                options=options,  # ty: ignore[invalid-argument-type]
            )


class MILPSquadOptimizer:
    """
    Picks the squad with the highest score, using integer programming.

    `SquadRequest.effort` is not used, as there is no search to make bigger or smaller.
    """

    def __init__(self, config: MILPConfig | None = None) -> None:
        self.config = config if config is not None else MILPConfig()

    def n_increments(self, effort: int | None = None) -> int:  # noqa: ARG002
        """One, as progress is only reported when the squad has been found."""
        return 1

    def optimize(self, request: SquadRequest) -> Squad:
        root_gameweek = (
            request.root_gameweek
            if request.root_gameweek is not None
            else min(request.gameweeks)
        )
        players = _candidates(request, root_gameweek)
        sale_prices = _sale_prices(request, root_gameweek)
        program = _YesNoProgram()
        owned = {player.player_id: program.add_variable() for player in players}
        _add_squad_rules(program, request, players, owned, sale_prices)
        for gameweek in request.gameweeks:
            _add_lineup(program, request, players, owned, gameweek, root_gameweek)

        result = program.solve(self.config)
        if result.x is None and result.status == OUT_OF_TIME:
            msg = f"The solver found no squad in {self.config.time_limit} seconds"
            raise RuntimeError(msg)
        if result.x is None:
            msg = (
                f"The solver found no legal squad within "
                f"£{request.scoring.budget / 10}m from {len(players)} players: "
                f"{result.message}"
            )
            raise ValueError(msg)
        if result.status == OUT_OF_TIME:
            logger.warning(
                "Stopped looking for a better squad after %s seconds. The best "
                "possible score is at most %.1f%% higher than this squad's.",
                self.config.time_limit,
                100 * result.mip_gap,
            )
        elif result.status != SOLVED:
            msg = f"The squad solver failed: {result.message}"
            raise RuntimeError(msg)

        # the solver's values can be very slightly different from 0 and 1
        chosen = [p for p in players if result.x[owned[p.player_id]] > 0.5]
        squad = _build_squad(request, chosen, sale_prices, root_gameweek)
        request.advance_progress(-result.fun)
        return squad


def _sale_prices(request: SquadRequest, root_gameweek: int) -> dict[int, int]:
    """The selling price of each player in the squad being replaced, if there is one."""
    if request.base_squad is None:
        return {}
    return {
        player.player_id: request.base_squad.get_sell_price_for_player(
            player, gameweek=root_gameweek, dbsession=request.dbsession
        )
        for player in request.base_squad.players
    }


def _build_squad(
    request: SquadRequest,
    chosen: list[SquadPlayer],
    sale_prices: dict[int, int],
    root_gameweek: int,
) -> Squad:
    """
    The squad of `chosen` players.

    Players kept from `request.base_squad` are not sold and bought again, so their
    purchase price doesn't change.
    """
    if request.base_squad is None:
        squad = Squad(budget=request.scoring.budget, season=request.season)
    else:
        squad = request.base_squad.copy()
        for player_id in sale_prices.keys() - {p.player_id for p in chosen}:
            squad.remove_player(
                player_id,
                price=sale_prices[player_id],
                gameweek=root_gameweek,
                dbsession=request.dbsession,
            )
    for player in chosen:
        if player.player_id not in sale_prices and not squad.add_player(
            copy.copy(player), gameweek=root_gameweek
        ):
            msg = f"The solver chose an illegal squad: could not add {player}"
            raise RuntimeError(msg)
    return squad


def _candidates(request: SquadRequest, root_gameweek: int) -> list[SquadPlayer]:
    """
    The players to choose from.

    If `request.remove_zero` is set, players with no predicted points are left out,
    unless they are in the squad being replaced or there would be too few in their
    position to fill a squad.
    """
    base_players = (
        {p.player_id: p for p in request.base_squad.players}
        if request.base_squad is not None
        else {}
    )
    cache = CandidateCache(root_gameweek, request.season)
    candidates: list[SquadPlayer] = []
    for position, n_needed in TOTAL_PER_POSITION.items():
        players = list_players(
            position=position,
            season=request.season,
            gameweek=root_gameweek,
            dbsession=request.dbsession,
        )
        if request.remove_zero:
            scoring = [
                p
                for p in players
                if p.player_id in base_players or _total_points(p, request) > 0
            ]
            if len(scoring) >= n_needed:
                players = scoring
        candidates += [
            base_players.get(player.player_id) or cache.get(player)
            for player in players
        ]
    return candidates


def _total_points(player: Player, request: SquadRequest) -> float:
    predicted = get_predicted_points_for_player(
        player, request.tag, request.season, dbsession=request.dbsession
    )
    return sum(predicted[gameweek] for gameweek in request.gameweeks)


def _add_squad_rules(
    program: _YesNoProgram,
    request: SquadRequest,
    players: list[SquadPlayer],
    owned: dict[int, int],
    sale_prices: dict[int, int],
) -> None:
    """
    Limit the number of players in each position and club, and their total price.

    Args:
        sale_prices: What it costs to keep each player in the squad being replaced.
    """
    for position, n_players in TOTAL_PER_POSITION.items():
        in_position = [p for p in players if p.position == position]
        program.limit(
            {owned[p.player_id]: 1 for p in in_position}, n_players, n_players
        )

    by_club: defaultdict[str, list[int]] = defaultdict(list)
    for player in players:
        by_club[player.team].append(owned[player.player_id])
    for variables in by_club.values():
        program.limit(dict.fromkeys(variables, 1), 0, MAX_PLAYERS_PER_CLUB)

    program.limit(
        {
            owned[p.player_id]: sale_prices.get(p.player_id, p.purchase_price)
            for p in players
        },
        0,
        request.scoring.budget,
    )


def _add_lineup(
    program: _YesNoProgram,
    request: SquadRequest,
    players: list[SquadPlayer],
    owned: dict[int, int],
    gameweek: int,
    root_gameweek: int,
) -> None:
    """
    Choose the starters, captain and bench order for one gameweek.

    The variables are worth what they add to the squad's score, so the solver picks the
    best lineup for a squad at the same time as picking the squad.
    """
    discount = get_discount_factor(root_gameweek, gameweek)
    bench_boost = gameweek == request.bench_boost_gameweek
    triple_captain = gameweek == request.triple_captain_gameweek
    weights = request.scoring.sub_weights

    starts: defaultdict[str, list[int]] = defaultdict(list)
    captains: list[int] = []
    # who is first, second and third on the bench, not including the goalkeeper
    outfield_bench: list[list[int]] = [[] for _ in weights.outfield]

    for player in players:
        points = (
            discount
            * get_predicted_points_for_player(
                player.player_id,
                request.tag,
                request.season,
                dbsession=request.dbsession,
            )[gameweek]
        )
        start = program.add_variable(points)
        # added to the points for starting
        captain = program.add_variable((2 if triple_captain else 1) * points)
        starts[player.position].append(start)
        captains.append(captain)

        is_goalkeeper = player.position == Position.GKP
        bench_weights = (weights.GKP,) if is_goalkeeper else weights.outfield
        bench = [
            program.add_variable((1 if bench_boost else weight) * points)
            for weight in bench_weights
        ]
        if not is_goalkeeper:
            for place, variable in zip(outfield_bench, bench, strict=True):
                place.append(variable)

        # start + bench places = owned: a player in the squad either starts or has one
        # place on the bench, and a player who isn't in it does neither
        program.limit(
            {start: 1, **dict.fromkeys(bench, 1), owned[player.player_id]: -1}, 0, 0
        )
        # captain <= start: only a starter can be captain
        program.limit({captain: 1, start: -1}, -np.inf, 0)

    all_starts = [variable for variables in starts.values() for variable in variables]
    program.limit(dict.fromkeys(all_starts, 1), N_STARTERS, N_STARTERS)
    for position, (fewest, most) in STARTERS_PER_POSITION.items():
        program.limit(dict.fromkeys(starts[position], 1), fewest, most)
    program.limit(dict.fromkeys(captains, 1), 1, 1)
    # The remaining goalkeeper has to be on the bench, so needs no limit.
    for place in outfield_bench:
        program.limit(dict.fromkeys(place, 1), 1, 1)
