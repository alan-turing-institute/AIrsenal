"""
Tests for the different types of remote error.

`get_entry_start_gameweek` looks for the first gameweek with picks in the API. It needs
to know the difference between a 404 error (try the next gameweek) and a connection
error (stop trying). Otherwise the pipeline could build a new squad for an entry that
already has one, if the API is down.
"""

import pytest
from curl_cffi import requests

from airsenal.remote.errors import (
    RemoteConnectionError,
    RemoteError,
    RemoteHTTPError,
)
from airsenal.remote.fpl_http import get_json


def test_every_remote_error_is_catchable_as_one():
    # Code that uses the database if the API fails only catches the base class.
    assert issubclass(RemoteConnectionError, RemoteError)
    assert issubclass(RemoteHTTPError, RemoteError)


def test_remote_error_is_a_runtime_error():
    # So it is caught by `except RuntimeError`, like NoFixtureDataError.
    assert issubclass(RemoteError, RuntimeError)


def test_status_error_carries_the_status():
    err = RemoteHTTPError("nope", 404)
    assert err.status_code == 404


def test_a_connection_failure_is_not_mistaken_for_a_status():
    assert not isinstance(RemoteConnectionError("down"), RemoteHTTPError)


class _Boom:
    """A session where every request raises `exc`."""

    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def get(self, *args: object, **kwargs: object) -> object:
        raise self.exc


def test_get_request_translates_a_connection_failure():
    session = _Boom(requests.exceptions.ConnectionError("x"))
    # attempts=1 so it doesn't wait to retry.
    with pytest.raises(RemoteConnectionError):
        get_json(session, "https://example.com/x", attempts=1)


class _Status:
    def __init__(self, code: int) -> None:
        self.status_code = code
        self.content = b"{}"
        self.text = ""

    def get(self, *args: object, **kwargs: object) -> "_Status":
        return self

    def raise_for_status(self) -> None:
        msg = f"{self.status_code}"
        raise requests.exceptions.HTTPError(msg)


def test_get_request_translates_a_bad_status_and_keeps_the_code():
    with pytest.raises(RemoteHTTPError) as excinfo:
        get_json(_Status(404), "https://example.com/x", attempts=1)
    assert excinfo.value.status_code == 404


def test_a_200_is_not_an_error():
    assert get_json(_Status(200), "https://example.com/x", attempts=1) == {}
