"""
Tests for the different types of remote error.

`get_entry_start_gameweek` looks for the first gameweek with picks in the API. It needs
to know the difference between a 404 error (try the next gameweek) and a connection
error (stop trying). Otherwise the pipeline could build a new squad for an entry that
already has one, if the API is down.
"""

from types import SimpleNamespace

import pytest
from curl_cffi import requests

from airsenal.remote import fpl_http
from airsenal.remote.errors import (
    RemoteConnectionError,
    RemoteError,
    RemoteHTTPError,
)
from airsenal.remote.fpl_http import get_json, post_json


def test_remote_errors_have_same_base_class():
    # Code that uses the database if the API fails only catches the base class.
    assert issubclass(RemoteConnectionError, RemoteError)
    assert issubclass(RemoteHTTPError, RemoteError)


def test_remote_error_is_a_runtime_error():
    # So it is caught by `except RuntimeError`, like NoFixtureDataError.
    assert issubclass(RemoteError, RuntimeError)


def test_http_error_has_status_code():
    err = RemoteHTTPError("nope", 404)
    assert err.status_code == 404


def test_connection_error_is_not_http_error():
    assert not isinstance(RemoteConnectionError("down"), RemoteHTTPError)


class _Boom:
    """A session where every request raises `exc`."""

    def __init__(self, exc: Exception) -> None:
        self.exc = exc

    def get(self, *args: object, **kwargs: object) -> object:
        raise self.exc


def test_get_json_connection_error():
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


def test_get_json_http_error():
    with pytest.raises(RemoteHTTPError) as excinfo:
        get_json(_Status(404), "https://example.com/x", attempts=1)
    assert excinfo.value.status_code == 404


def test_get_json_success():
    assert get_json(_Status(200), "https://example.com/x", attempts=1) == {}


class _Sequence:
    """A session that gives each of these answers in turn, raising any exceptions."""

    def __init__(self, *answers: object) -> None:
        self.answers = list(answers)

    def get(self, *args: object, **kwargs: object) -> object:
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    post = get


@pytest.fixture
def waits(monkeypatch):
    """The times waited between attempts, without waiting."""
    seconds: list[float] = []
    monkeypatch.setattr(fpl_http, "time", SimpleNamespace(sleep=seconds.append))
    return seconds


@pytest.mark.parametrize(
    "failure",
    [
        _Status(503),
        requests.exceptions.ConnectionError("x"),
        requests.exceptions.Timeout("x"),
    ],
)
def test_get_json_tries_again(waits, failure):
    session = _Sequence(failure, failure, _Status(200))
    assert get_json(session, "https://example.com/x") == {}
    assert len(waits) == 2


def test_get_json_gives_up_after_last_attempt(waits):
    session = _Sequence(*[_Status(503)] * 3, _Status(200))
    with pytest.raises(RemoteHTTPError) as excinfo:
        get_json(session, "https://example.com/x")
    assert excinfo.value.status_code == 503
    assert len(waits) == 2


def test_get_json_does_not_retry_client_errors(waits):
    """A 404 can be the expected answer, e.g. for a gameweek without any picks."""
    with pytest.raises(RemoteHTTPError):
        get_json(_Sequence(_Status(404), _Status(200)), "https://example.com/x")
    assert waits == []


def test_get_json_response_is_not_json():
    page = _Status(200)
    page.content = b"<html>"
    with pytest.raises(RemoteError, match="not valid JSON"):
        get_json(page, "https://example.com/x")


@pytest.mark.parametrize(
    ("failure", "error"),
    [
        (_Status(503), RemoteHTTPError),
        (requests.exceptions.ConnectionError("x"), RemoteConnectionError),
        (requests.exceptions.Timeout("x"), RemoteConnectionError),
    ],
)
def test_post_json_is_never_tried_again(waits, failure, error):
    """The API may have acted on the first request, e.g. by making transfers."""
    session = _Sequence(failure, _Status(200))
    with pytest.raises(error):
        post_json(session, "https://example.com/x", {})
    assert len(session.answers) == 1
    assert waits == []
