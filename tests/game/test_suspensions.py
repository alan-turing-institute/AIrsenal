import pytest

from airsenal.game.suspensions import one_yellow_from_suspension


@pytest.mark.parametrize(
    ("n_yellow_cards", "gameweek", "expected"),
    [(4, 19, True), (4, 20, False), (3, 10, False), (5, 10, False), (9, 32, True)],
)
def test_one_yellow_from_suspension(n_yellow_cards, gameweek, expected):
    """Five yellow cards only lead to a suspension by gameweek 19."""
    assert one_yellow_from_suspension(n_yellow_cards, gameweek) is expected
