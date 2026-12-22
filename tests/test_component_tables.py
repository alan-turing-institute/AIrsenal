"""
Tests that apply to every model and optimizer that can be chosen by name.

There are eight kinds of component (see `docs/adding-a-model.md`), each with a dict of
names to classes or functions in its package's `__init__.py`. These are all in `TABLES`,
so anything added to them is tested automatically. Every component must work with no
arguments, and have the methods in its protocol.

Six of the kinds can also be chosen on the command line, and are in `NAMING_FLAGS`. The
others are point components, which can only be turned on or off, and transfer
strategies, which depend on the move being made.
"""

import pytest
from typer.testing import CliRunner

from airsenal.cli.main import app
from airsenal.optimization.squad_optimizers import SQUAD_OPTIMIZERS
from airsenal.optimization.transfer_optimizers import TRANSFER_OPTIMIZERS
from airsenal.optimization.transfer_strategies import TRANSFER_STRATEGIES
from airsenal.prediction.minutes_models import MINUTES_MODELS
from airsenal.prediction.player_models import PLAYER_MODELS
from airsenal.prediction.point_components import POINT_COMPONENTS
from airsenal.prediction.points_models import POINTS_MODELS
from airsenal.prediction.team_models import TEAM_MODELS

TABLES = {
    "points model": (POINTS_MODELS, ("fit", "predict")),
    "player model": (PLAYER_MODELS, ("fit", "predict_involvement")),
    "minutes model": (MINUTES_MODELS, ("predict",)),
    "point component": (POINT_COMPONENTS, ("fit", "expected_points")),
    "team model": (
        TEAM_MODELS,
        ("fit", "add_new_team", "predict_score_n_proba", "predict_outcome_proba"),
    ),
    "transfer strategy": (TRANSFER_STRATEGIES, ("propose",)),
    "squad optimizer": (SQUAD_OPTIMIZERS, ("optimize",)),
    "transfer optimizer": (TRANSFER_OPTIMIZERS, ("search",)),
}

ENTRIES = [(kind, name) for kind, (table, _) in TABLES.items() for name in table]


@pytest.mark.parametrize(("kind", "name"), ENTRIES)
def test_every_component_can_be_created_without_arguments(kind, name):
    """Every component can be created without any arguments."""
    table, _methods = TABLES[kind]
    assert table[name]() is not None


@pytest.mark.parametrize(("kind", "name"), ENTRIES)
def test_every_component_has_protocol_methods(kind, name):
    """
    Every component has the methods in its protocol.

    The type checker checks their arguments and return types, using the type of each
    table. We don't use isinstance (with runtime_checkable protocols), as it only checks
    that the names exist.
    """
    table, methods = TABLES[kind]
    component = table[name]()
    for method in methods:
        assert callable(getattr(component, method)), f"{name} has no {method}()"


# The command whose --help must list every name in the table. Point components and
# transfer strategies have no flag (see the module docstring).
NAMING_FLAGS = {
    "points model": ("predict", "--points-model"),
    "player model": ("predict", "--player-model"),
    "minutes model": ("predict", "--minutes-model"),
    "team model": ("predict", "--team-model"),
    "squad optimizer": ("optimize squad", "--squad-optimizer"),
    "transfer optimizer": ("optimize transfers", "--transfer-optimizer"),
}


@pytest.mark.parametrize(
    ("kind", "command", "flag"), [(k, c, f) for k, (c, f) in NAMING_FLAGS.items()]
)
def test_every_name_is_a_command_line_option(kind, command, flag):
    """Every name in a table can be selected by its command-line flag."""
    table, _methods = TABLES[kind]
    # use a wide terminal, so that long names aren't split across lines
    result = CliRunner(env={"COLUMNS": "200"}).invoke(app, [*command.split(), "--help"])
    assert result.exit_code == 0, result.output
    # remove any line breaks added by Rich
    help_text = " ".join(result.output.split())
    assert flag in help_text
    for name in table:
        assert name in help_text, f"{flag} does not list {name}"
