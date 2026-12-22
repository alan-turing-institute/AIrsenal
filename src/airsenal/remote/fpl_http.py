"""The FPL API's URL, and functions for making requests to it."""

import json
import time
from typing import Any

from curl_cffi.requests.exceptions import ConnectionError, HTTPError

from airsenal.remote.errors import (
    RemoteConnectionError,
    RemoteError,
    RemoteHTTPError,
)

API_HOME = "https://fantasy.premierleague.com/api"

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

    Tries to connect up to `attempts` times, a second apart. All errors are types of
    `RemoteError`: `RemoteConnectionError` if the API could not be reached, or
    `RemoteHTTPError` (which has the status code) for a non-200 response.
    """
    msg = f"{err_msg}: Failed to connect to FPL API when requesting {url}"
    for attempt in range(1, attempts + 1):
        try:
            r = session.get(url, headers=headers or {}, params=params)
            break
        except ConnectionError as e:
            if attempt == attempts:
                raise RemoteConnectionError(msg) from e
            time.sleep(1)
    else:
        raise RemoteConnectionError(msg)

    if r.status_code == 200:
        return json.loads(r.content.decode("utf-8"))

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
    headers = {
        "Content-Type": "application/json; charset=UTF-8",
        "X-Requested-With": "XMLHttpRequest",
        **(headers or {}),
    }
    resp = session.post(url, json=data, headers=headers)
    if "non_form_errors" in resp.text or "non_field_errors" in resp.text:
        msg = f"{resp.text}\n{err_msg}"
        raise RemoteError(msg)
    try:
        resp.raise_for_status()
    except HTTPError as e:
        msg = f"{err_msg}: {e} {resp.text}"
        raise RemoteHTTPError(msg, resp.status_code) from e
