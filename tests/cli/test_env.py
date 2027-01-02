import logging
import os

import pytest

from airsenal.cli.env import print_env, redact_db_password


def test_print_env_hides_secrets(caplog):
    """Printing all settings shows that credentials are set, but not their values."""
    os.environ["FPL_PASSWORD"] = "hunter2"
    os.environ["DISCORD_WEBHOOK"] = "https://discord.com/api/webhooks/secret"
    os.environ["FPL_TEAM_ID"] = "123456"
    try:
        with caplog.at_level(logging.INFO):
            print_env()
    finally:
        del os.environ["FPL_PASSWORD"]
        del os.environ["DISCORD_WEBHOOK"]

    output = caplog.text
    assert "hunter2" not in output
    assert "webhooks/secret" not in output
    assert "FPL_PASSWORD: ***" in output
    assert "DISCORD_WEBHOOK: ***" in output
    # other settings are still shown
    assert "FPL_TEAM_ID: 123456" in output


@pytest.mark.parametrize(
    ("connection_string", "expected"),
    [
        ("postgresql://bob:pw@host/airsenal", "postgresql://bob:***@host/airsenal"),
        ("postgresql://bob:p@w:x@host/airsenal", "postgresql://bob:***@host/airsenal"),
        ("sqlite:////data/fpl.db", "sqlite:////data/fpl.db"),
    ],
    ids=["postgres", "password with an @", "sqlite"],
)
def test_database_password_is_hidden(connection_string, expected):
    assert redact_db_password(connection_string) == expected
