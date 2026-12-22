"""Positions and chips."""

from airsenal.game.enums import Chip, Position


def test_position_equals_string():
    """
    The enum can be used like a string.

    It is compared with strings in database queries and dictionary keys.
    """
    assert Position.GKP == "GKP"
    assert "GKP" in {Position.GKP: 1}


def test_position_converts_to_string():
    """
    `str()` of a member is its value, not "Position.GKP".

    Otherwise "Position.GKP" would be used in the logs and database.
    """
    assert f"{Position.GKP}" == "GKP"
    assert str(Position.MID) == "MID"
    assert "{}".format(Position.DEF) == "DEF"  # noqa: UP032


def test_position_orders():
    assert Position.back_to_front() == (
        Position.GKP,
        Position.DEF,
        Position.MID,
        Position.FWD,
    )
    assert Position.front_to_back() == tuple(reversed(Position.back_to_front()))


def test_position_orders_include_every_position():
    assert set(Position.back_to_front()) == set(Position)
    assert set(Position.front_to_back()) == set(Position)


def test_chip_values_match_database():
    """These strings are saved in TransferSuggestion.chip_played."""
    assert {c.value for c in Chip} == {
        "wildcard",
        "free_hit",
        "bench_boost",
        "triple_captain",
    }


def test_only_wildcard_and_free_hit_rebuild_squad():
    assert Chip.WILDCARD.rebuilds_squad
    assert Chip.FREE_HIT.rebuilds_squad
    assert not Chip.BENCH_BOOST.rebuilds_squad
    assert not Chip.TRIPLE_CAPTAIN.rebuilds_squad
