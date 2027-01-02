"""How the FPL API's news about a player is worded."""

import re

# The date itself is a day and month, without a year. "Suspended" is not part of the
# match, as it is the reason rather than the date.
_RETURN_DATE = re.compile(r"(?:Expected back|(?<=Suspended )until)\s+(\d+\s\w{3})")
_CHANCE_OR_NO_DATE = re.compile(
    r"unknown return date|\d+% chance of playing", re.IGNORECASE
)
_LEFT_CLUB = re.compile(
    r"\b(has joined|loan to|on loan|has departed|has returned to|signed by)\b",
    re.IGNORECASE,
)


def find_return_date(news: str) -> str | None:
    """The day and month a player is due back, e.g. "01 Jun", if the news has one."""
    match = _RETURN_DATE.search(news)
    return match.group(1) if match else None


def get_reason(news: str) -> str:
    """The news without any return date or chance of playing."""
    return _CHANCE_OR_NO_DATE.sub("", _RETURN_DATE.sub("", news)).strip(" -")


def has_left_club(news: str) -> bool:
    """Whether the news says a player has gone to another club, including on loan."""
    return _LEFT_CLUB.search(news) is not None
