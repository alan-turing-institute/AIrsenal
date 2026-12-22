"""Downloading files over HTTP, resuming if interrupted."""

from pathlib import Path

from curl_cffi import requests
from curl_cffi.requests.exceptions import RequestException

from airsenal.remote.errors import RemoteError

DEFAULT_CHUNK_SIZE = 1024 * 1024


def download_with_resume(
    url: str,
    dest: Path,
    attempts: int = 5,
    timeout: float = 30.0,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> Path:
    """
    Download `url` to `dest`, continuing from where a failed attempt stopped.

    This only requests the part of the file that has not been downloaded yet. If the
    server doesn't support this (it ignores the `Range` header and returns 200 rather
    than 206), the download starts again from the beginning.

    Raises:
        RemoteError: If every attempt fails.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()

    for attempt in range(1, attempts + 1):
        existing = dest.stat().st_size if dest.exists() else 0
        headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
        resp = None
        try:
            resp = session.get(
                url,
                headers=headers,
                stream=True,
                timeout=timeout,
            )
            resp.raise_for_status()

            # A 200 status means the server ignored Range, so start the file again.
            mode = "ab" if existing > 0 and resp.status_code != 200 else "wb"

            with open(dest, mode) as f:
                for chunk in resp.iter_content(chunk_size=chunk_size):
                    if chunk:
                        f.write(chunk)

            return dest

        except RequestException as e:
            if attempt == attempts:
                msg = f"Failed to download {url} after {attempts} attempts"
                raise RemoteError(msg) from e
        finally:
            if resp is not None:
                resp.close()

    return dest
