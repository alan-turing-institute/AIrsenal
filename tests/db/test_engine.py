"""Tests for choosing which database to use."""

from pathlib import Path

import pytest

from airsenal.core import env
from airsenal.db.engine import get_connection_string


def test_default_is_in_airsenal_home():
    assert get_connection_string() == f"sqlite:///{env.AIRSENAL_HOME / 'data.db'}"


def test_sqlite_file(monkeypatch):
    monkeypatch.setattr(env, "AIRSENAL_DB_FILE", str(Path("/data/fpl.db")))
    assert get_connection_string() == "sqlite:////data/fpl.db"


@pytest.fixture
def postgres(monkeypatch):
    monkeypatch.setattr(env, "AIRSENAL_DB_URI", "localhost:5432")
    monkeypatch.setattr(env, "AIRSENAL_DB_USER", "bob")
    monkeypatch.setattr(env, "AIRSENAL_DB_PASSWORD", "test")


def test_postgres(postgres):
    assert get_connection_string() == "postgresql://bob:test@localhost:5432/airsenal"


@pytest.mark.parametrize("missing", ["AIRSENAL_DB_USER", "AIRSENAL_DB_PASSWORD"])
def test_postgres_needs_user_and_password(postgres, monkeypatch, missing):
    monkeypatch.setattr(env, missing, None)
    with pytest.raises(KeyError, match=missing):
        get_connection_string()


def test_file_and_postgres_raises(postgres, monkeypatch):
    monkeypatch.setattr(env, "AIRSENAL_DB_FILE", "fpl.db")
    with pytest.raises(RuntimeError, match="only ONE"):
        get_connection_string()
