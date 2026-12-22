import os

import pytest

from airsenal.core.env import (
    AIRSENAL_ENV_KEYS,
    SECRET_ENV_KEYS,
    delete_env,
    get_env,
    save_env,
)


@pytest.fixture
def unset_login():
    """Unset FPL_LOGIN, and restore its original value after the test."""
    original = get_env("FPL_LOGIN", str)
    delete_env("FPL_LOGIN")
    yield
    delete_env("FPL_LOGIN")
    if original is not None:
        save_env("FPL_LOGIN", original)


def test_get_env_returns_none_if_not_set(unset_login):
    assert get_env("FPL_LOGIN", str) is None


def test_get_env_converts_type():
    os.environ["FPL_TEAM_ID"] = "123456"
    assert get_env("FPL_TEAM_ID", int) == 123456


def test_get_env_unknown_key_raises():
    with pytest.raises(KeyError):
        get_env("INVALID_KEY", str)


def test_save_env(unset_login):
    save_env("FPL_LOGIN", "TEST")
    assert get_env("FPL_LOGIN", str) == "TEST"


def test_delete_env(unset_login):
    save_env("FPL_LOGIN", "TEST")
    delete_env("FPL_LOGIN")
    assert get_env("FPL_LOGIN", str) is None


def test_secret_keys_are_known_keys():
    """A key with a typo in SECRET_ENV_KEYS would not be hidden."""
    assert set(AIRSENAL_ENV_KEYS) >= SECRET_ENV_KEYS
