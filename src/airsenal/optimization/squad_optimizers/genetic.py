"""A `SquadOptimizer` that uses the genetic algorithm."""

from airsenal.optimization.protocols import SquadRequest
from airsenal.optimization.squad_optimizers.genetic_algorithm import (
    GeneticAlgorithmConfig,
    SquadOpt,
    make_new_squad,
)
from airsenal.squad.squad import SQUAD_SIZE, Squad

__all__ = ["GeneticAlgorithmConfig", "GeneticSquadOptimizer"]


class GeneticSquadOptimizer:
    """Picks a squad with a DEAP genetic algorithm."""

    def __init__(self, config: GeneticAlgorithmConfig | None = None) -> None:
        self.config = config if config is not None else GeneticAlgorithmConfig()

    def _config_for(self, effort: int | None) -> GeneticAlgorithmConfig:
        """This optimizer's settings, scaled to an effort budget if one was given."""
        return self.config if effort is None else self.config.scaled(effort)

    def n_increments(self, effort: int | None = None) -> int:
        return self._config_for(effort).n_generations

    def optimize(self, request: SquadRequest) -> Squad:
        config = self._config_for(request.effort)
        if request.base_squad is not None:
            return self._replace_squad(request, request.base_squad, config)
        return make_new_squad(
            request.gameweeks,
            tag=request.tag,
            root_gameweek=request.root_gameweek,
            season=request.season,
            remove_zero=request.remove_zero,
            scoring=request.scoring,
            bench_boost_gameweek=request.bench_boost_gameweek,
            triple_captain_gameweek=request.triple_captain_gameweek,
            ga_config=config,
            on_generation=(
                request.advance_progress if request.progress is not None else None
            ),
            dbsession=request.dbsession,
        )

    @staticmethod
    def _replace_squad(
        request: SquadRequest, base_squad: Squad, config: GeneticAlgorithmConfig
    ) -> Squad:
        """Change any number of `base_squad`'s players."""
        opt = SquadOpt(
            request.gameweeks,
            request.tag,
            root_gameweek=request.root_gameweek,
            season=request.season,
            bench_boost_gameweek=request.bench_boost_gameweek,
            triple_captain_gameweek=request.triple_captain_gameweek,
            remove_zero=request.remove_zero,
            scoring=request.scoring,
            base_squad=base_squad,
            max_transfers=SQUAD_SIZE,
            dbsession=request.dbsession,
        )
        best_individual, _ = opt.optimize(
            config,
            on_generation=(
                request.advance_progress if request.progress is not None else None
            ),
        )
        squad = opt.build_squad(best_individual)
        if squad is None:
            msg = "The genetic squad search returned an illegal squad"
            raise RuntimeError(msg)
        return squad
