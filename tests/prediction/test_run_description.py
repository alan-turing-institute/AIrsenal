"""
Tests for the names of the models saved for each run.

`airsenal replay` saves these in its JSON, so that we know which models were used when
comparing replays. The name of a wrapper should include the model inside it, as several
models can have the same wrapper.
"""

from airsenal.prediction.player_models import ConstantPlayerModel
from airsenal.prediction.points_models import ComponentPointsModel
from airsenal.prediction.points_models.component import describe_component
from airsenal.prediction.team_models import build_team_model
from airsenal.prediction.team_models.constant import ConstantTeamModel


def test_description_is_class_name():
    """The class name is used by default."""
    assert describe_component(ConstantTeamModel()) == "ConstantTeamModel"
    assert describe_component(ConstantPlayerModel()) == "ConstantPlayerModel"


def test_wrapped_model_description_includes_both_names():
    """
    The default team model is a wrapper around `XGTeamModel`.

    `ConwayMaxwellScorelines` is only the distribution of goals, so on its own doesn't
    tell us which model predicted the expected goals.
    """
    assert (
        describe_component(build_team_model("xg"))
        == "ConwayMaxwellScorelines(XGTeamModel)"
    )


def test_points_model_description_includes_wrapped_model():
    """
    The points model's description includes the wrapped team model.

    This is what is saved in a replay's `config` with the default models.
    """
    described = ComponentPointsModel().describe()
    assert described["points_model"] == "ComponentPointsModel"
    assert described["team_model"] == "ConwayMaxwellScorelines(XGTeamModel)"
    assert described["player_model"] == "XGPlayerModel"


def test_description_of_model_without_wrapper():
    """Models that already predict scorelines don't have a wrapper."""
    assert describe_component(build_team_model("constant")) == "ConstantTeamModel"
