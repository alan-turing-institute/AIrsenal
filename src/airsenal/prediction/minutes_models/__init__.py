"""
Minutes models: one module per way of predicting how long a player will play.

`MINUTES_MODELS` maps a `--minutes-model` name to a zero-argument factory.
"""

from collections.abc import Callable

from airsenal.core.lookup import lookup
from airsenal.prediction.minutes_models.fitting import WeightedMinutesConfig
from airsenal.prediction.minutes_models.recent import (
    RecentMinutesConfig,
    RecentMinutesModel,
)
from airsenal.prediction.minutes_models.weighted import WeightedMinutesModel
from airsenal.prediction.protocols import MinutesModel

# Better than `recent` at predicting minutes in every season it was tested on. See
# docs/minutes-models.md.
DEFAULT_MINUTES_MODEL = "weighted"
MINUTES_MODELS: dict[str, Callable[[], MinutesModel]] = {
    "recent": RecentMinutesModel,
    "weighted": WeightedMinutesModel,
}


def build_minutes_model(name: str = DEFAULT_MINUTES_MODEL) -> MinutesModel:
    """The named minutes model, with its own default settings."""
    return lookup(MINUTES_MODELS, name, "minutes model")()


__all__ = [
    "DEFAULT_MINUTES_MODEL",
    "MINUTES_MODELS",
    "RecentMinutesConfig",
    "RecentMinutesModel",
    "WeightedMinutesConfig",
    "WeightedMinutesModel",
    "build_minutes_model",
]
