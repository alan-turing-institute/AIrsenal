import pytest

from airsenal.game.player_news import find_return_date, get_reason, has_left_club


@pytest.mark.parametrize(
    ("news", "return_date", "reason"),
    [
        ("Knee injury - Expected back 01 Jun", "01 Jun", "Knee injury"),
        ("Back injury - Expected back 14 Dec", "14 Dec", "Back injury"),
        ("Suspended until 5 Dec", "5 Dec", "Suspended"),
        ("Back injury - Unknown return date", None, "Back injury"),
        ("Suspended - unknown return date", None, "Suspended"),
        ("Knock - 75% chance of playing", None, "Knock"),
        ("Red card suspension", None, "Red card suspension"),
        ("", None, ""),
    ],
)
def test_return_date_and_reason(news, return_date, reason):
    assert find_return_date(news) == return_date
    assert get_reason(news) == reason


@pytest.mark.parametrize(
    ("news", "left"),
    [
        ("Has joined Lyon permanently.", True),
        ("has joined Porto on loan for the rest of the season.", True),
        ("Season-long loan to Benfica", True),
        ("has departed the club as a free agent.", True),
        ("has returned to Getafe CF", True),
        ("Signed by CD Tondela", True),
        ("Ineligible to face his parent club on 1/11. - Expected back 09 Nov", False),
        ("Knee injury - Unknown return date", False),
        # from Transfermarkt, for time at another club before joining this one
        ("Transferred to Burnley", False),
        ("", False),
    ],
)
def test_has_left_club(news, left):
    assert has_left_club(news) is left
