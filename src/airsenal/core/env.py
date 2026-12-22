"""AIrsenal's environment variables, and where they are stored."""

import os
from collections.abc import Callable
from pathlib import Path
from typing import Concatenate

from platformdirs import user_data_dir

# Set on import, but not created. Use `airsenal_home()` before writing to it.
if "AIRSENAL_HOME" in os.environ:
    AIRSENAL_HOME = Path(os.environ["AIRSENAL_HOME"])
else:
    AIRSENAL_HOME = Path(user_data_dir("airsenal"))


def airsenal_home() -> Path:
    """The directory for AIrsenal's own files, created if it doesn't exist."""
    AIRSENAL_HOME.mkdir(parents=True, exist_ok=True)
    return AIRSENAL_HOME


AIRSENAL_ENV_KEYS = [
    "FPL_TEAM_ID",
    "FPL_LOGIN",
    "FPL_PASSWORD",
    "FPL_LEAGUE_ID",
    "AIRSENAL_DB_FILE",
    "AIRSENAL_DB_URI",
    "AIRSENAL_DB_USER",
    "AIRSENAL_DB_PASSWORD",
    "DISCORD_WEBHOOK",
]

# Credentials, which are hidden by `airsenal env get` with no argument.
SECRET_ENV_KEYS = frozenset(
    {
        "FPL_PASSWORD",
        "AIRSENAL_DB_PASSWORD",
        # anyone with the URL can post to the channel
        "DISCORD_WEBHOOK",
    }
)


def check_valid_key[**P, R](
    func: Callable[Concatenate[str, P], R],
) -> Callable[Concatenate[str, P], R]:
    """Check that a function's key is a valid AIrsenal setting before calling it."""

    def wrapper(key: str, /, *args: P.args, **kwargs: P.kwargs) -> R:
        if key not in AIRSENAL_ENV_KEYS:
            msg = f"{key} is not a known AIrsenal environment variable"
            raise KeyError(msg)
        return func(key, *args, **kwargs)

    # functools.wraps would erase the Concatenate signature the type checker needs here
    wrapper.__name__ = func.__name__  # ty: ignore[missing-attribute]
    wrapper.__doc__ = func.__doc__
    return wrapper


@check_valid_key
def save_env(key: str, value: str) -> None:
    with open(airsenal_home() / key, "w") as f:
        f.write(value)


@check_valid_key
def delete_env(key: str) -> None:
    (AIRSENAL_HOME / key).unlink(missing_ok=True)
    os.environ.pop(key, None)


@check_valid_key
def get_env[T](key: str, return_type: Callable[[str], T]) -> T | None:
    if key in os.environ:
        return return_type(os.environ[key])
    if os.path.exists(AIRSENAL_HOME / key):
        with open(AIRSENAL_HOME / key) as f:
            return return_type(f.read().strip())
    return None


try:
    FPL_TEAM_ID = get_env("FPL_TEAM_ID", int)
    FPL_LEAGUE_ID = get_env("FPL_LEAGUE_ID", int)
except ValueError as e:
    msg = (
        "FPL_TEAM_ID and FPL_LEAGUE_ID must be valid integers if set. "
        "Please check your environment variables/files."
    )
    raise ValueError(msg) from e

FPL_LOGIN = get_env("FPL_LOGIN", str)
FPL_PASSWORD = get_env("FPL_PASSWORD", str)
# Set once, on import, and used by `db/engine.py`. Use `get_env` instead for values
# that could change while running, such as the Discord webhook.
AIRSENAL_DB_FILE = get_env("AIRSENAL_DB_FILE", str)
AIRSENAL_DB_URI = get_env("AIRSENAL_DB_URI", str)
AIRSENAL_DB_USER = get_env("AIRSENAL_DB_USER", str)
AIRSENAL_DB_PASSWORD = get_env("AIRSENAL_DB_PASSWORD", str)
