"""Logs include the module they came from at debug level."""

import logging
from collections.abc import Iterator

import pytest

from airsenal.core.console import console
from airsenal.core.logging import configure_logging, get_logger


@pytest.fixture(autouse=True)
def _restore_logger() -> Iterator[None]:
    logger = logging.getLogger("airsenal")
    handlers, level = logger.handlers, logger.level
    try:
        yield
    finally:
        logger.handlers, logger.level = handlers, level


def _emit(level: int | str) -> str:
    configure_logging(level)
    with console.capture() as capture:
        get_logger("airsenal.prediction.predict").warning("fitting")
    return capture.get()


@pytest.mark.parametrize("level", [logging.DEBUG, "DEBUG"])
def test_debug_logs_include_module_name(level):
    assert "airsenal.prediction.predict:" in _emit(level)


def test_other_levels_only_log_message():
    output = _emit(logging.INFO)
    assert "fitting" in output
    assert "airsenal.prediction.predict" not in output


def test_logs_from_scripts_are_shown():
    """The scripts in `tools` are called `__main__` when they are run."""
    assert get_logger("__main__").parent is logging.getLogger("airsenal")
    assert get_logger("airsenal.db").name == "airsenal.db"
