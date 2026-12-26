"""Tests for how errors and the logging options are handled by every command."""

import logging

import pytest
from typer.testing import CliRunner

from airsenal.cli import main as main_module
from airsenal.core.lookup import ConfigError


@pytest.mark.parametrize(
    ("options", "level"),
    [([], logging.INFO), (["-v"], logging.DEBUG), (["-q"], logging.WARNING)],
)
def test_logging_level(monkeypatch, options, level):
    levels = []
    monkeypatch.setattr(main_module, "configure_logging", levels.append)
    result = CliRunner().invoke(main_module.app, [*options, "env", "names"])
    assert result.exit_code == 0
    assert levels == [level]


def test_verbose_and_quiet_cannot_be_used_together():
    result = CliRunner().invoke(main_module.app, ["-v", "-q", "env", "names"])
    assert result.exit_code == 2
    assert "FPL_TEAM_ID" not in result.stdout


def test_config_error_is_shown_without_traceback(monkeypatch, capsys):
    """These are mistakes in the options, so the message is all the user needs."""

    def fail():
        msg = "Unknown team model 'nope'"
        raise ConfigError(msg)

    monkeypatch.setattr(main_module, "app", fail)
    with pytest.raises(SystemExit) as error:
        main_module.main_cli()
    assert error.value.code == 2
    assert capsys.readouterr().err.strip() == "Error: Unknown team model 'nope'"
