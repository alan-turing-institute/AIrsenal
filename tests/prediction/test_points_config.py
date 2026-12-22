"""
Tests for choosing which point components to predict.

These check that the choice of components is passed on to the points model, as otherwise
the options would do nothing. tests/cli/test_cli.py tests the command line options.
"""

import pytest

from airsenal.pipeline import AIrsenalPipeline
from airsenal.prediction.point_components import PointsConfig
from airsenal.prediction.points_models import ComponentPointsModel
from airsenal.prediction.run import make_predictedscore_table


def test_all_components_are_included_by_default():
    """Every component is predicted if no options are set."""
    config = PointsConfig()
    assert (config.bonus, config.cards, config.saves, config.def_con) == (
        True,
        True,
        True,
        True,
    )


def test_config_is_immutable():
    with pytest.raises(AttributeError):
        PointsConfig().bonus = False


@pytest.mark.parametrize("component", ["bonus", "cards", "saves", "def_con"])
def test_component_settings_are_passed_to_prediction(monkeypatch, component):
    """
    The pipeline passes on the setting for each component.

    The function that makes the predictions is replaced, so nothing is fitted.
    """
    seen = {}

    def record(**kwargs):
        seen.update(kwargs)
        return "tag"

    monkeypatch.setattr("airsenal.pipeline.run.make_predictedscore_table", record)

    config = PointsConfig(**{component: False})
    pipeline = AIrsenalPipeline(points_model=ComponentPointsModel(points=config))
    pipeline.predict([1, 2], dbsession=None)

    assert seen["points_model"].points is config
    assert component not in config.component_names()
    # the others haven't changed
    assert all(
        other in config.component_names()
        for other in ("bonus", "cards", "saves", "def_con")
        if other != component
    )


def test_both_config_and_components_raises():
    """It is an error to give both, rather than ignoring the config."""
    with pytest.raises(ValueError, match="not both"):
        ComponentPointsModel(points=PointsConfig(), components=[])


def test_gameweeks_are_required():
    """
    `make_predictedscore_table` has no default gameweeks.

    The default is set by the pipeline, and having another here could be inconsistent.
    """
    with pytest.raises(TypeError):
        make_predictedscore_table()  # ty: ignore[missing-argument]
