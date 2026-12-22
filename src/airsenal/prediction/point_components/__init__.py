"""
Point components: one module per part of an FPL score.

`POINT_COMPONENTS` maps a name to a zero-argument factory, like the other
component tables. Appearance, attacking and defending points have nothing to fit:
they apply the scoring rules to the team, player and minutes predictions. The
other four are averages of a player's past points, shrunk towards a group average
with empirical Bayes.

`PointsConfig` decides which of them a run uses. Only the four fitted components
can be turned off, which skips fitting them and leaves them out of the total.
"""

from collections.abc import Callable
from dataclasses import dataclass

from airsenal.core.lookup import lookup
from airsenal.prediction.point_components.actual import (
    RESIDUAL,
    actual_component_points,
)
from airsenal.prediction.point_components.appearance import AppearanceComponent
from airsenal.prediction.point_components.attacking import (
    AttackingComponent,
    get_attacking_points,
)
from airsenal.prediction.point_components.bonus import BonusComponent, fit_bonus_points
from airsenal.prediction.point_components.cards import CardComponent, fit_card_points
from airsenal.prediction.point_components.def_con import DefConComponent, fit_def_con
from airsenal.prediction.point_components.defending import (
    DefendingComponent,
    get_defending_points,
)
from airsenal.prediction.point_components.empirical_bayes import mean_group_prior
from airsenal.prediction.point_components.saves import SaveComponent, fit_save_points
from airsenal.prediction.protocols import PointComponent

POINT_COMPONENTS: dict[str, Callable[[], PointComponent]] = {
    "appearance": AppearanceComponent,
    "attacking": AttackingComponent,
    "defending": DefendingComponent,
    "bonus": BonusComponent,
    "cards": CardComponent,
    "saves": SaveComponent,
    "def_con": DefConComponent,
}

# Included in every run, whatever its configuration: these apply the scoring rules
# to the predictions of the other models, with nothing to fit.
ALWAYS_PREDICTED = ("appearance", "attacking", "defending")


def build_point_component(name: str) -> PointComponent:
    """The named component, with its own default settings."""
    return lookup(POINT_COMPONENTS, name, "point component")()


@dataclass(frozen=True)
class PointsConfig:
    """
    Which components of an FPL score to predict.

    Each flag turns off one of the fitted components, which skips fitting it and
    leaves that component out of the total. The three in `ALWAYS_PREDICTED` have
    no flag.
    """

    bonus: bool = True
    cards: bool = True
    saves: bool = True
    def_con: bool = True

    def component_names(self) -> list[str]:
        """The components a run with this configuration predicts, in table order."""
        optional = {
            "bonus": self.bonus,
            "cards": self.cards,
            "saves": self.saves,
            "def_con": self.def_con,
        }
        return [
            name
            for name in POINT_COMPONENTS
            if name in ALWAYS_PREDICTED or optional[name]
        ]

    def components(self) -> list[PointComponent]:
        """Those components, built but not yet fitted."""
        return [build_point_component(name) for name in self.component_names()]


__all__ = [
    "ALWAYS_PREDICTED",
    "POINT_COMPONENTS",
    "RESIDUAL",
    "AppearanceComponent",
    "AttackingComponent",
    "BonusComponent",
    "CardComponent",
    "DefConComponent",
    "DefendingComponent",
    "PointsConfig",
    "SaveComponent",
    "actual_component_points",
    "build_point_component",
    "fit_bonus_points",
    "fit_card_points",
    "fit_def_con",
    "fit_save_points",
    "get_attacking_points",
    "get_defending_points",
    "mean_group_prior",
]
