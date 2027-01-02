"""
Pick a whole new squad, as a wildcard or free hit does.

Every player can change, so this uses a whole-squad optimizer rather than searching
individual transfers.
"""

from dataclasses import replace

from airsenal.optimization.protocols import (
    Proposal,
    SquadOptimizer,
    SquadRequest,
    TransferRequest,
    progress_total,
)
from airsenal.optimization.squad_optimizers import build_squad_optimizer


class FullSquadStrategy:
    """Rebuild the squad from scratch within its sale value."""

    @staticmethod
    def _optimizer(request: TransferRequest) -> SquadOptimizer:
        """The whole-squad optimizer set in the request, or the default."""
        return request.squad_optimizer or build_squad_optimizer()

    def n_increments(self, request: TransferRequest) -> int:
        return (
            progress_total(self._optimizer(request), effort=request.n_iterations) or 1
        )

    def propose(self, request: TransferRequest) -> Proposal:
        move = request.move
        request.squad.sort()
        players_out = [p.player_id for p in request.squad.players]
        budget = request.squad.sale_value(request.root_gameweek)

        gameweeks = request.gameweeks
        if not move.carry_forward:
            # a free hit is reverted afterwards, so only this gameweek's score counts
            gameweeks = [request.transfer_gameweek]

        new_squad = self._optimizer(request).optimize(
            SquadRequest(
                gameweeks=gameweeks,
                tag=request.tag,
                season=request.season,
                root_gameweek=request.root_gameweek,
                scoring=replace(request.scoring, budget=budget),
                base_squad=request.squad,
                bench_boost_gameweek=request.bench_boost_gameweek,
                triple_captain_gameweek=request.triple_captain_gameweek,
                effort=request.n_iterations,
                progress=lambda _best_score: request.advance_progress(),
            )
        )
        new_squad.sort()
        players_in = [p.player_id for p in new_squad.players]
        return Proposal(
            new_squad,
            # a player kept from the old squad is not a transfer
            players_in=[p for p in players_in if p not in players_out],
            players_out=[p for p in players_out if p not in players_in],
        )
