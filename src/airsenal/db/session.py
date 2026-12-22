"""The database engine and sessions, created on first use rather than on import."""

import os
from collections.abc import Generator
from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from airsenal.core.caching import clear_query_caches
from airsenal.db.engine import get_connection_string
from airsenal.db.models import Base


class _DatabaseState:
    """The process's engine and default session."""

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
    """Stop a forked child process from using the parent's database connections.

    `dispose(close=False)` means the parent's connections are not closed, and the child
    opens its own when it needs them.

    The query caches are kept, as they contain values rather than ORM objects so are
    still valid in the child.
    """
    if _db.engine is not None:
        _db.engine.dispose(close=False)
    _db.default_session = None


if hasattr(os, "register_at_fork"):  # pragma: no branch - posix only
    os.register_at_fork(after_in_child=_reset_engine_after_fork)


def get_engine() -> Engine:
    """
    The process-wide engine, created on first use.

    This also creates the database tables if they do not exist yet.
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
    `dbsession` if one is given, otherwise the default session.

    Functions with a `dbsession: Session | None = None` argument should use this to get
    the session, which is created on first use.
    """
    if dbsession is not None:
        return dbsession
    if _db.default_session is None:
        _db.default_session = create_session()
    return _db.default_session


def configure_database(connection_string: str | None = None) -> None:
    """
    Set the database to use, replacing any existing engine and session.

    Args:
        connection_string: A SQLAlchemy connection string. If None, uses the one from
            `get_connection_string`.
    """
    _db.reset(connection_string)
    # cached query results are from the previous database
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
