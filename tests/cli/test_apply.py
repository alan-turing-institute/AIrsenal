"""
Tests for the commands that change your FPL team.

The functions they use are replaced, so nothing is sent to the FPL API.
"""

import pytest
from typer.testing import CliRunner

from airsenal.cli import apply
from airsenal.cli.main import app
from airsenal.core.lookup import ConfigError


@pytest.fixture
def calls(monkeypatch):
    calls = []
    for name in ("make_transfers", "set_lineup"):
        monkeypatch.setattr(
            apply,
            name,
            lambda team_id, _name=name, **kwargs: calls.append(
                (_name, team_id, kwargs)
            ),
        )
    return calls


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ([], {"skip_check": False, "dry_run": False}),
        (["--yes"], {"skip_check": True, "dry_run": False}),
        (["--dry-run"], {"skip_check": False, "dry_run": True}),
    ],
)
@pytest.mark.parametrize(
    ("command", "functions"),
    [("transfers", ["make_transfers", "set_lineup"]), ("lineup", ["set_lineup"])],
)
def test_options_are_used_by_every_step(calls, command, functions, options, expected):
    """For example, `--dry-run` must not set the lineup after the transfers."""
    result = CliRunner().invoke(
        app, ["apply", command, "--fpl-team-id", "42", *options]
    )
    assert result.exit_code == 0
    assert calls == [(name, 42, expected) for name in functions]


@pytest.mark.parametrize("command", ["transfers", "lineup"])
def test_unexpected_error_says_to_check_team(monkeypatch, calls, command):
    def fail(*_args, **_kwargs):
        msg = "bank is negative"
        raise ValueError(msg)

    monkeypatch.setattr(
        apply, {"transfers": "make_transfers", "lineup": "set_lineup"}[command], fail
    )
    error = CliRunner().invoke(app, ["apply", command]).exception
    assert isinstance(error, RuntimeError)
    assert "manually" in str(error)
    assert isinstance(error.__cause__, ValueError)
    # the lineup isn't set if the transfers failed
    assert calls == []


@pytest.mark.parametrize("command", ["transfers", "lineup"])
def test_config_error_is_not_changed(monkeypatch, calls, command):
    """It already says how to fix the problem."""

    def fail(*_args, **_kwargs):
        msg = "run `airsenal predict` first"
        raise ConfigError(msg)

    monkeypatch.setattr(
        apply, {"transfers": "make_transfers", "lineup": "set_lineup"}[command], fail
    )
    error = CliRunner().invoke(app, ["apply", command]).exception
    assert isinstance(error, ConfigError)
    assert str(error) == "run `airsenal predict` first"
