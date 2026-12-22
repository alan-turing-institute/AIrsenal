"""
Caching for database queries, with a way to clear all the caches at once.

**Don't use `lru_cache` on a function that takes a `Session`**. A Session is hashed
by identity, so the cache would be specific to one session object, and could return
stale results without any error.

Use `cache_ignoring_session` instead, which caches on the other arguments (e.g. a
player id, date or season), and registers the cache here so it can be cleared when
the database changes.
"""

from collections.abc import Callable, Iterator
from contextvars import ContextVar
from functools import lru_cache, wraps
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

P = ParamSpec("P")
R = TypeVar("R")

_caches: list[Callable[[], None]] = []

# The session for the current call. A ContextVar rather than a global so that threads
# (e.g. the progress consumer in the transfer search) don't share a session.
_current_session: ContextVar["Session | None"] = ContextVar(
    "airsenal_query_session", default=None
)


def cache_ignoring_session(
    maxsize: int | None = 128,
) -> Callable[[Callable[..., R]], Callable[..., R]]:
    """
    Cache a query function on its arguments, but never on its `dbsession`.

    The session is still passed to the function if the result is not in the cache, but
    is not part of the cache key. All other arguments must be hashable, so use a player
    id rather than a Player, for example.
    """

    def decorate(func: Callable[..., R]) -> Callable[..., R]:
        @lru_cache(maxsize=maxsize)
        def cached(*args: Any, **kwargs: Any) -> R:
            return func(*args, dbsession=_current_session.get(), **kwargs)

        @wraps(func)
        def wrapper(*args: Any, dbsession: "Session | None" = None, **kwargs: Any) -> R:
            token = _current_session.set(dbsession)
            try:
                return cached(*args, **kwargs)
            finally:
                _current_session.reset(token)

        wrapper.cache_clear = cached.cache_clear  # ty: ignore[missing-attribute]
        wrapper.cache_info = cached.cache_info  # ty: ignore[missing-attribute]
        register_cache(cached)
        return wrapper

    return decorate


def register_cache(cached: object) -> None:
    """Register an `lru_cache`-wrapped function so it can be cleared."""
    clear = getattr(cached, "cache_clear", None)
    if clear is None:
        msg = f"{cached!r} has no cache_clear; is it wrapped in lru_cache?"
        raise TypeError(msg)
    _caches.append(clear)


def clear_query_caches() -> None:
    """
    Clear all cached query results.

    Call this after changing anything the cached queries read, such as filling the
    fixture table or switching to a different database.
    """
    for clear in _caches:
        clear()


def registered_caches() -> Iterator[Callable[[], None]]:
    """The registered cache-clearing callables, for tests and diagnostics."""
    yield from _caches
