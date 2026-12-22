"""Tests for the Squad class: adding and removing players, and its constraints."""

import logging

import pytest

from airsenal.game.season import CURRENT_SEASON
from airsenal.squad.lineup import order_substitutes
from airsenal.squad.pricing import selling_price_from_api
from airsenal.squad.squad import Squad
from tests.conftest import session_scope

TEST_SEASON = CURRENT_SEASON


def test_add_player_by_id(fill_players):
    """A player can be added by id."""
    with session_scope() as ts:
        t = Squad(season=TEST_SEASON)
        added_ok = t.add_player(50, dbsession=ts)
        assert added_ok


def test_add_player_by_name(fill_players):
    """A player can be added by name."""
    with session_scope() as ts:
        t = Squad(season=TEST_SEASON)
        added_ok = t.add_player("Alice", dbsession=ts)
        assert added_ok


def test_cant_add_same_player(fill_players):
    """A player already in the squad cannot be added again."""
    with session_scope() as ts:
        t = Squad(season=TEST_SEASON)
        added_ok = t.add_player(1, dbsession=ts)
        assert added_ok
        added_ok = t.add_player(1, dbsession=ts)
        assert not added_ok


def test_cant_add_too_many_per_position(fill_players):
    """At most 2 keepers, 5 defenders, 5 midfielders and 3 forwards."""
    with session_scope() as ts:
        t = Squad(season=TEST_SEASON)
        # keepers
        assert t.add_player("Alice", dbsession=ts)
        assert t.add_player("Bob", dbsession=ts)
        assert not t.add_player("Pedro", dbsession=ts)
        # defenders
        assert t.add_player("Carla", dbsession=ts)
        assert t.add_player("Donald", dbsession=ts)
        assert t.add_player("Erica", dbsession=ts)
        assert t.add_player("Frank", dbsession=ts)
        assert t.add_player("Gerry", dbsession=ts)
        assert not t.add_player("Stefan", dbsession=ts)


def test_cant_add_too_many_per_squad(fill_players):
    """At most three players from the same club."""
    with session_scope() as ts:
        t = Squad(season=TEST_SEASON)
        assert t.add_player(1, dbsession=ts)
        assert t.add_player(21, dbsession=ts)
        assert t.add_player(41, dbsession=ts)
        assert not t.add_player(61, dbsession=ts)


def test_cant_exceed_budget():
    """Players can't be added if there isn't enough money for them."""
    with session_scope() as ts:
        t = Squad(season=TEST_SEASON)
        added_ok = True
        added_ok = added_ok and t.add_player(45, dbsession=ts)
        added_ok = added_ok and t.add_player(46, dbsession=ts)
        added_ok = added_ok and t.add_player(47, dbsession=ts)
        added_ok = added_ok and t.add_player(48, dbsession=ts)
        added_ok = added_ok and t.add_player(49, dbsession=ts)
        added_ok = added_ok and t.add_player(50, dbsession=ts)
        added_ok = added_ok and t.add_player(51, dbsession=ts)
        added_ok = added_ok and t.add_player(52, dbsession=ts)
        added_ok = added_ok and t.add_player(53, dbsession=ts)
        added_ok = added_ok and t.add_player(54, dbsession=ts)
        added_ok = added_ok and t.add_player(55, dbsession=ts)
        added_ok = added_ok and t.add_player(56, dbsession=ts)
        added_ok = added_ok and t.add_player(57, dbsession=ts)
        added_ok = added_ok and t.add_player(58, dbsession=ts)
        added_ok = added_ok and t.add_player(59, dbsession=ts)
        assert not added_ok


def test_remove_player(fill_players):
    """A player can be added and then removed."""
    with session_scope() as ts:
        t = Squad(season=TEST_SEASON)
        t.add_player(1, dbsession=ts)
        assert len(t.players) == 1
        assert t.num_position["GKP"] == 1
        t.remove_player(1, use_api=False, dbsession=ts)
        assert len(t.players) == 0
        assert t.num_position["GKP"] == 0
        assert t.budget == 1000


def test_empty_squad(fill_players):
    """Getting the expected points of an empty squad is an error."""
    t = Squad()
    with pytest.raises(RuntimeError) as errmsg:
        t.get_expected_points("dummy", 1)
    assert str(errmsg.value) == (
        "Squad is incomplete: 0 of 15 players (), with 1000 in the bank"
    )


def test_an_incomplete_squad_says_who_is_in_it_and_what_is_left(fill_players):
    """This helps to find out what went wrong, such as running out of money."""
    with session_scope() as ts:
        t = Squad(season=TEST_SEASON)
        t.add_player("Alice", dbsession=ts)
        with pytest.raises(RuntimeError, match="1 of 15 players") as errmsg:
            t.get_expected_points("dummy", 1)
    assert "Alice" in str(errmsg.value)
    assert f"with {t.budget} in the bank" in str(errmsg.value)


def test_order_substitutes():
    t = Squad()

    class MockPlayer:
        def __init__(self, points, is_starting, name, squad):
            self.predicted_points = {0: {0: points}}
            self.is_starting = is_starting
            self.name = name
            self.squad = squad
            self.sub_position = None

    players = [
        MockPlayer(10, False, "a", "A"),
        MockPlayer(9, False, "b", "B"),
        MockPlayer(8, False, "c", "C"),
        MockPlayer(11, True, "d", "D"),
    ]

    t.players = players
    order_substitutes(t.players, 0, 0)

    expected_sub_positions = [0, 1, 2, None]
    for player, sub_position in zip(players, expected_sub_positions, strict=False):
        assert player.sub_position == sub_position

    # test the logic that's used in __repr__ as well
    subs = [p for p in t.players if not p.is_starting]
    subs.sort(key=lambda p: p.sub_position)
    expected_names = ["a", "b", "c"]
    for player, expected_name in zip(subs, expected_names, strict=False):
        assert player.name == expected_name


def test_get_expected_points():
    t = Squad()

    class MockPlayer:
        def __init__(
            self,
            name,
            squad,
            position,
            points,
            is_starting,
            is_captain,
            is_vice_captain,
        ):
            self.name = name
            self.squad = squad
            self.position = position
            self.predicted_points = {0: {0: points}}
            self.is_starting = is_starting
            self.sub_position = None
            self.is_captain = is_captain
            self.is_vice_captain = is_vice_captain

        def calc_predicted_points(self, tag):
            pass

    # 3 pts captain (x2 = 6pts, or x3 = 9pts for TC)
    # 2 pts starters
    # 1 pt subs
    players = [
        MockPlayer("a", "A", "GKP", 2, True, False, False),
        MockPlayer("b", "B", "GKP", 1, False, False, False),  # sub 1
        MockPlayer("c", "C", "DEF", 2, True, False, False),
        MockPlayer("d", "D", "DEF", 2, True, False, False),
        MockPlayer("e", "E", "DEF", 2, True, False, False),
        MockPlayer("f", "F", "DEF", 1, False, False, False),  # sub 2
        MockPlayer("g", "G", "DEF", 1, False, False, False),  # sub 3
        MockPlayer("h", "H", "MID", 2, True, False, False),
        MockPlayer("i", "I", "MID", 2, True, False, False),
        MockPlayer("j", "J", "MID", 2, True, False, False),
        MockPlayer("k", "K", "MID", 2, True, False, False),
        MockPlayer("l", "L", "MID", 1, False, False, False),  # sub 4
        MockPlayer("m", "M", "FWD", 3, True, True, False),  # captain
        MockPlayer("n", "N", "FWD", 2, True, False, True),  # vice-captain
        MockPlayer("o", "O", "FWD", 2, True, False, False),
    ]

    t.players = players
    t.num_position = {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}

    # no chips
    assert t.get_expected_points(0, 0) == 26
    # bench boost
    assert t.get_expected_points(0, 0, bench_boost=True) == 30
    # triple captain
    assert t.get_expected_points(0, 0, triple_captain=True) == 29


class _Recorder(logging.Handler):
    """Collect log records rather than printing them."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def squad_logs():
    """All the log records from pricing.py."""
    logger = logging.getLogger("airsenal.squad.pricing")
    handler = _Recorder()
    original_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        yield handler.records
    finally:
        logger.removeHandler(handler)
        logger.setLevel(original_level)


class FakeFetcher:
    """A fake FPLDataFetcher that returns the given picks."""

    def __init__(self, picks=None, error=None):
        self.picks = picks if picks is not None else {}
        self.error = error

    def get_current_picks(self, fpl_team_id=None):  # noqa: ARG002
        if self.error is not None:
            raise self.error
        return self.picks


def test_selling_price_comes_from_the_picks_for_a_player_we_own(squad_logs):
    fetcher = FakeFetcher(picks={7: {"element": 7, "selling_price": 62}})

    assert selling_price_from_api(7, "Owned Player", fetcher=fetcher) == 62
    assert squad_logs == []


def test_a_player_we_do_not_own_has_no_selling_price_and_is_not_a_failure(squad_logs):
    """
    There is no selling price or warning for players the entry doesn't have.

    The optimizer calculates prices for squads that are different to the entry's current
    one, such as on a wildcard. So this is expected, and the price is None.
    """
    fetcher = FakeFetcher(picks={7: {"element": 7, "selling_price": 62}})

    assert selling_price_from_api(999, "Unowned Player", fetcher=fetcher) is None
    assert [record.levelno for record in squad_logs] == [logging.DEBUG]


def test_failing_to_reach_the_api_does_warn(squad_logs):
    """There is a warning if the selling price couldn't be checked."""
    fetcher = FakeFetcher(error=RuntimeError("not logged in"))

    assert selling_price_from_api(7, "Owned Player", fetcher=fetcher) is None
    assert [record.levelno for record in squad_logs] == [logging.WARNING]


def test_a_pick_without_a_usable_price_warns_rather_than_raising(squad_logs):
    fetcher = FakeFetcher(picks={7: {"element": 7}})

    assert selling_price_from_api(7, "Owned Player", fetcher=fetcher) is None
    assert [record.levelno for record in squad_logs] == [logging.WARNING]
