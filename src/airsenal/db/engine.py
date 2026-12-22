"""
Working out which database to use.

This uses the attributes of the `env` module, so change them there to use a different
database.
"""

from airsenal.core import env


def get_connection_string() -> str:
    """
    The SQLAlchemy URL for the configured database.

    Uses postgres if `AIRSENAL_DB_URI` is set, which also needs `AIRSENAL_DB_USER` and
    `AIRSENAL_DB_PASSWORD`. Otherwise uses SQLite, with the file `AIRSENAL_DB_FILE` or
    `$AIRSENAL_HOME/data.db` by default. `AIRSENAL_DB_URI` and `AIRSENAL_DB_FILE` can't
    both be set.
    """
    if (env.AIRSENAL_DB_FILE is not None) and (env.AIRSENAL_DB_URI is not None):
        msg = "Please choose only ONE of AIRSENAL_DB_FILE and AIRSENAL_DB_URI"
        raise RuntimeError(msg)

    # postgres database specified by: AIRSENAL_DB{_URI, _USER, _PASSWORD}
    if env.AIRSENAL_DB_URI is not None:
        if env.AIRSENAL_DB_PASSWORD is None:
            msg = "AIRSENAL_DB_PASSWORD must be defined when using a postgres database"
            raise KeyError(msg)
        if env.AIRSENAL_DB_USER is None:
            msg = "AIRSENAL_DB_USER must be defined when using a postgres database"
            raise KeyError(msg)

        return (
            f"postgresql://{env.AIRSENAL_DB_USER}:"
            f"{env.AIRSENAL_DB_PASSWORD}@{env.AIRSENAL_DB_URI}/airsenal"
        )

    # sqlite database in a local file with path specified by AIRSENAL_DB_FILE,
    # or AIRSENAL_HOME / data.db by default
    if env.AIRSENAL_DB_FILE is not None:
        return f"sqlite:///{env.AIRSENAL_DB_FILE}"
    return f"sqlite:///{env.airsenal_home() / 'data.db'}"
