import pytest

from airsenal.core.lookup import ConfigError, lookup

TABLE = {"basic": object, "other": object}


def test_lookup_returns_entry():
    assert lookup(TABLE, "basic", "dummy model") is object


def test_lookup_unknown_name_lists_valid_names():
    with pytest.raises(ConfigError, match=r"Unknown dummy model 'nope'.*basic, other"):
        lookup(TABLE, "nope", "dummy model")
