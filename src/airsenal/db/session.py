"""Lazily-created engine and sessions. Nothing here runs at import."""

import os
from collections.abc import Generator
from contextlib import contextmanager

from sqlalchemy import create_engine, delete, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from airsenal.core.caching import clear_query_caches
from airsenal.db.engine import get_connection_string
from airsenal.db.models import (
    Base,
    PlayerPrediction,
    Transaction,
    TransferSuggestion,
)


class _DatabaseState:
    """The process's engine and default session, created on first use, not at import."""

    def __init__(self) -> None:
        self.connection_string: str | None = None
        self.engine: Engine | None = None
        self.default_session: Session | None = None

    def reset(self, connection_string: str | None = None) -> None:
        if self.default_session is not None:
            self.default_session.close()
        if self.engine is not None:
            self.engine.dispose()
        self.connection_string = connection_string
        self.engine = None
        self.default_session = None


_db = _DatabaseState()


def _reset_engine_after_fork() -> None:
    """Stop a forked child from sharing the parent's database connection.

    `dispose(close=False)` abandons the inherited pool without closing the
    connections the parent still uses; the child opens its own on next use.

    The query caches are kept: they hold plain values, not ORM objects, so they
    are still valid in the child.
    """
    if _db.engine is not None:
        _db.engine.dispose(close=False)
    _db.default_session = None


if hasattr(os, "register_at_fork"):  # pragma: no branch - posix only
    os.register_at_fork(after_in_child=_reset_engine_after_fork)


def get_engine() -> Engine:
    """
    The process-wide engine, created on first use.

    The tables are created if they do not exist yet, so callers do not have to know
    whether this is a fresh database.
    """
    if _db.engine is None:
        _db.engine = create_engine(_db.connection_string or get_connection_string())
        Base.metadata.create_all(_db.engine)
    return _db.engine


def create_session() -> Session:
    """Create a new session bound to the process-wide engine."""
    return sessionmaker(bind=get_engine(), autoflush=False)()


def get_session(dbsession: Session | None = None) -> Session:
    """
    `dbsession` if one is given, else the package's default session.

    The default session is created on first use. This is how a
    `dbsession: Session | None = None` default is resolved at call time rather
    than at import time.
    """
    if dbsession is not None:
        return dbsession
    if _db.default_session is None:
        _db.default_session = create_session()
    return _db.default_session


def configure_database(connection_string: str | None = None) -> None:
    """
    Point the package at a database, discarding any existing engine and session.

    Args:
        connection_string: A SQLAlchemy connection string. If None, the string is
            resolved from the environment by `get_connection_string` on next use.
    """
    _db.reset(connection_string)
    # cached query answers describe the database we were pointed at before
    clear_query_caches()


@contextmanager
def session_scope() -> Generator[Session]:
    """Provide a transactional scope around a series of operations."""
    dbsession = create_session()
    try:
        yield dbsession
        dbsession.commit()
    except Exception:
        dbsession.rollback()
        raise
    finally:
        dbsession.close()


def clean_database() -> None:
    """Drop every table and create them again, empty."""
    engine = get_engine()
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)


def clean_generated_data(
    keep_team_id: int | None = None,
    dbsession: Session | None = None,
) -> dict[str, int]:
    """
    Delete the rows AIrsenal generates, keeping the ingested FPL data.

    A full rebuild through `clean_database` drops every table, throwing away the
    ingested teams, fixtures, results, players, attributes and scores along with
    the generated rows. A replay or a fresh prediction run only needs the
    generated rows gone, so this deletes those and leaves the ingested data in
    place.

    Every `player_prediction` and `transfer_suggestion` row is deleted, since
    both are recomputed from the ingested data. Transactions are the squad
    history that `airsenal db update` relies on, so `keep_team_id` protects one
    team's rows: when it is given, only transactions belonging to other teams
    are deleted, which clears the dummy teams a replay leaves behind while
    keeping your own squad. When it is None every transaction is deleted.

    Returns the number of rows deleted per table, keyed by table name.
    """
    dbsession = get_session(dbsession)

    deleted: dict[str, int] = {}
    for model in (PlayerPrediction, TransferSuggestion):
        deleted[model.__tablename__] = (
            dbsession.scalar(select(func.count()).select_from(model)) or 0
        )
        dbsession.execute(delete(model))

    transactions = delete(Transaction)
    count = select(func.count()).select_from(Transaction)
    if keep_team_id is not None:
        transactions = transactions.where(Transaction.fpl_team_id != keep_team_id)
        count = count.where(Transaction.fpl_team_id != keep_team_id)
    deleted[Transaction.__tablename__] = dbsession.scalar(count) or 0
    dbsession.execute(transactions)

    dbsession.commit()
    # Cached query answers describe rows that no longer exist.
    clear_query_caches()
    return deleted
