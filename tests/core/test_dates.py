from datetime import UTC, date, datetime

import pytest

from airsenal.core.dates import parse_date, parse_datetime


@pytest.mark.parametrize(
    "value",
    [
        "2026-01-03",
        "2026-01-03T15:00:00Z",
        "3 January 2026",
        date(2026, 1, 3),
        datetime(2026, 1, 3, 15, tzinfo=UTC),
    ],
)
def test_parse_date(value):
    """The result is never a datetime, which can't be compared with a date."""
    parsed = parse_date(value)
    assert type(parsed) is date
    assert parsed == date(2026, 1, 3)


def test_parse_datetime():
    expected = datetime(2026, 1, 3, 15, tzinfo=UTC)
    assert parse_datetime("2026-01-03T15:00:00Z") == expected
    assert parse_datetime(expected) == expected


def test_invalid_date_raises():
    with pytest.raises(ValueError, match="Unable to parse date: not a date"):
        parse_date("not a date")
