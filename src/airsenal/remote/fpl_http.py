"""The FPL API's URL, and functions for making requests to it."""

import json
import time
from typing import Any

from curl_cffi.requests.exceptions import HTTPError, RequestException

from airsenal.remote.errors import (
    RemoteConnectionError,
    RemoteError,
    RemoteHTTPError,
)

API_HOME = "https://fantasy.premierleague.com/api"

# How long to wait for a response to each request.
TIMEOUT_SECONDS = 30

# The type of a curl_cffi Session. This is Any because curl_cffi has no type annotations
# for the methods used here, despite including py.typed.
type Session = Any


def get_json(
    session: Session,
    url: str,
    headers: dict[str, str] | None = None,
    err_msg: str = "Unable to access FPL API",
    attempts: int = 3,
    **params: Any,
) -> Any:
    """
    GET a URL and return the decoded JSON body.

    Tries up to `attempts` times, a second apart, if there is no response or the server
    has an error (a 5xx status). All errors are types of `RemoteError`:
    `RemoteConnectionError` if there was no response, or `RemoteHTTPError` (which has
    the status code) for a non-200 response.
    """
    msg = f"{err_msg}: Failed to connect to FPL API when requesting {url}"
    for attempt in range(1, attempts + 1):
        try:
            r = session.get(url, headers=headers or {}, params=params)
        except RequestException as e:
            if attempt == attempts:
                raise RemoteConnectionError(msg) from e
        else:
            if r.status_code < 500 or attempt == attempts:
                break
        time.sleep(1)
    else:
        raise RemoteConnectionError(msg)

    if r.status_code == 200:
        try:
            return json.loads(r.content.decode("utf-8"))
        except ValueError as e:
            msg = f"{err_msg}: The response from {url} is not valid JSON"
            raise RemoteError(msg) from e

    try:
        r.raise_for_status()
    except HTTPError as e:
        msg = f"{err_msg}: {e}"
        raise RemoteHTTPError(msg, r.status_code) from e
    msg = (
        f"Unexpected error requesting {url}: "
        f"code={r.status_code}, content={r.content.decode('utf-8')}"
    )
    raise RemoteError(msg)


def post_json(
    session: Session,
    url: str,
    data: Any,
    headers: dict[str, str] | None = None,
    err_msg: str = "Failed to post data to FPL API",
) -> None:
    """
    POST data to a URL as JSON.

    This is never tried again, as the API may have acted on a request even if there was
    no response. All errors are types of `RemoteError`, as for `get_json`.
    """
    headers = {
        "Content-Type": "application/json; charset=UTF-8",
        "X-Requested-With": "XMLHttpRequest",
        **(headers or {}),
    }
    try:
        resp = session.post(url, json=data, headers=headers)
    except RequestException as e:
        msg = (
            f"{err_msg}\nThere was no response from the FPL API, but the request may "
            "have been received. Check your team on the website before trying again."
        )
        raise RemoteConnectionError(msg) from e
    if "non_form_errors" in resp.text or "non_field_errors" in resp.text:
        msg = f"{resp.text}\n{err_msg}"
        raise RemoteError(msg)
    try:
        resp.raise_for_status()
    except HTTPError as e:
        msg = f"{err_msg}: {e} {resp.text}"
        raise RemoteHTTPError(msg, resp.status_code) from e
