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


def test_everything_is_predicted_by_default():
    """Every component is predicted if no options are set."""
    config = PointsConfig()
    assert (config.bonus, config.cards, config.saves, config.def_con) == (
        True,
        True,
        True,
        True,
    )


def test_the_config_is_immutable():
    with pytest.raises(AttributeError):
        PointsConfig().bonus = False


@pytest.mark.parametrize("component", ["bonus", "cards", "saves", "def_con"])
def test_each_component_reaches_the_prediction(monkeypatch, component):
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


def test_a_config_and_a_list_of_components_are_not_both_accepted():
    """It is an error to give both, rather than ignoring the config."""
    with pytest.raises(ValueError, match="not both"):
        ComponentPointsModel(points=PointsConfig(), components=[])


def test_a_window_must_be_given():
    """
    `make_predictedscore_table` has no default gameweeks.

    The default is set by the pipeline, and having another here could be inconsistent.
    """
    with pytest.raises(TypeError):
        make_predictedscore_table()  # ty: ignore[missing-argument]
