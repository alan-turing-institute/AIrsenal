"""
Looking up models and algorithms by name.

Models and algorithms are chosen by name on the command line. Each kind of component
has a dict of names to factories, typed with the protocol they implement. `lookup`
gets an entry from one of these, with an error listing the valid names if it is not
found.
"""

from collections.abc import Mapping


class ConfigError(ValueError):
    """
    An invalid name or option was given on the command line.

    `main_cli` in `cli/main.py` reports this as a bad option, with exit code 2, rather
    than as a crash.
    """


def lookup[T](table: Mapping[str, T], name: str, kind: str) -> T:
    """The entry registered under `name`, or a ConfigError naming the valid ones."""
    try:
        return table[name]
    except KeyError:
        msg = f"Unknown {kind} '{name}'. Choose from: {', '.join(sorted(table))}"
        raise ConfigError(msg) from None
