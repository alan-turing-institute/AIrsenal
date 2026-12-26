"""
Tests for the chip timing rules, with made-up fixtures and a made-up squad.

Every player in the squad is from a different club, so each one can be given a blank or
a double gameweek separately.
"""

from dataclasses import dataclass, field

import pytest

from airsenal.entry import chips as entry_chips
from airsenal.game.enums import Chip
from airsenal.optimization import chip_timing
from airsenal.optimization import run_transfers as rt
from airsenal.optimization.chip_timing import (
    can_field_eleven,
    decide_chips,
    gameweeks_from_decisions,
)
from airsenal.optimization.moves import ChipGameweeks
from tests.fake_chips import ChipFetcher

POSITIONS = ["GKP"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3
CLUBS = [f"C{i:02d}" for i in range(20)]


@dataclass
class _Player:
    player_id: int
    team: str
    position: str
    points: float = 2.0
    is_captain: bool = False
    is_vice_captain: bool = False
    predicted_points: dict = field(default_factory=dict)

    def calc_predicted_points(self, tag):
        self.predicted_points = {tag: dict.fromkeys(range(1, 39), self.points)}


@dataclass
class _Squad:
    players: list


@dataclass
class _Fixture:
    home_team: str
    away_team: str


def _squad(best: int = 0) -> _Squad:
    """Fifteen players, one per club C00-C14, with player `best` the captain."""
    players = [
        _Player(i, CLUBS[i], position, points=10.0 if i == best else 2.0)
        for i, position in enumerate(POSITIONS)
    ]
    return _Squad(players)


def _normal() -> list[_Fixture]:
    return [_Fixture(CLUBS[2 * i], CLUBS[2 * i + 1]) for i in range(10)]


def _blank(missing: set[str]) -> list[_Fixture]:
    """A gameweek in which every club in `missing` has no fixture."""
    return [f for f in _normal() if not {f.home_team, f.away_team} & missing]


def _double(clubs: list[str], home: bool = True) -> list[_Fixture]:
    """A normal gameweek plus a second fixture for each of `clubs`."""
    extra = [_Fixture(club, "C19") if home else _Fixture("C19", club) for club in clubs]
    return _normal() + extra


class _Fit:
    def is_injured_or_suspended(self, season, current_gameweek, fixture_gameweek):  # noqa: ARG002
        return False


@pytest.fixture
def fixtures(monkeypatch):
    """Change a gameweek's fixtures with `fixtures[gameweek] = [...]`."""
    by_gameweek: dict[int, list[_Fixture]] = {}

    def get_fixtures_for_gameweeks(gameweeks, season=None, dbsession=None):
        (gameweek,) = gameweeks
        return by_gameweek.get(gameweek, _normal())

    monkeypatch.setattr(
        chip_timing, "get_fixtures_for_gameweeks", get_fixtures_for_gameweeks
    )
    monkeypatch.setattr(chip_timing, "get_max_gameweek", lambda *a, **k: 38)
    monkeypatch.setattr(chip_timing, "get_player", lambda *a, **k: _Fit())
    monkeypatch.setattr(chip_timing, "known_absence_probability", lambda *a, **k: 0.0)
    monkeypatch.setattr(chip_timing, "get_session", lambda *a, **k: None)
    return by_gameweek


ALL_CHIPS = frozenset(Chip)


def _chips(decisions):
    return [chip for _, chip, _ in decisions]


def test_no_chips_in_normal_gameweeks(fixtures):
    decisions = decide_chips(_squad(), ALL_CHIPS, [3, 4, 5], "tag", season="2526")
    assert _chips(decisions) == [None, None, None]


def test_free_hit_if_blank_leaves_fewer_than_eleven(fixtures):
    # both goalkeepers have a blank
    fixtures[4] = _blank({CLUBS[0], CLUBS[1]})

    decisions = decide_chips(_squad(), ALL_CHIPS, [3, 4, 5], "tag", season="2526")

    assert _chips(decisions) == [None, Chip.FREE_HIT, None]


@pytest.mark.parametrize(
    ("probability", "chip"), [(1.0, Chip.FREE_HIT), (0.5, None), (0.0, None)]
)
def test_known_absences_do_not_count_towards_eleven(
    fixtures, monkeypatch, probability, chip
):
    """Unless they only miss one of two fixtures in the gameweek."""
    fixtures[4] = _blank({CLUBS[2]})
    monkeypatch.setattr(
        chip_timing, "known_absence_probability", lambda *a, **k: probability
    )
    decisions = decide_chips(_squad(), ALL_CHIPS, [4], "tag", season="2526")
    assert _chips(decisions) == [chip]


def test_no_chip_if_blank_leaves_full_eleven(fixtures):
    fixtures[4] = _blank({CLUBS[2]})

    decisions = decide_chips(_squad(), ALL_CHIPS, [4], "tag", season="2526")

    assert _chips(decisions) == [None]


def test_bench_boost_if_whole_squad_has_double(fixtures):
    fixtures[6] = _double(CLUBS[:15])

    decisions = decide_chips(_squad(), ALL_CHIPS, [6], "tag", season="2526")

    assert _chips(decisions) == [Chip.BENCH_BOOST]


def test_triple_captain_if_captain_has_double_with_home_match(fixtures):
    fixtures[6] = _double([CLUBS[9]])

    decisions = decide_chips(_squad(best=9), ALL_CHIPS, [6], "tag", season="2526")

    assert _chips(decisions) == [Chip.TRIPLE_CAPTAIN]


def test_no_triple_captain_if_both_matches_are_away(fixtures):
    """
    Triple captain isn't played if both of the captain's games are away.

    The wildcard and free hit are both available, and there are no other blanks or
    doubles coming up, so a free hit is played instead.
    """
    fixtures[6] = [
        f for f in _normal() if CLUBS[9] not in (f.home_team, f.away_team)
    ] + [_Fixture("C19", CLUBS[9]), _Fixture("C18", CLUBS[9])]

    decisions = decide_chips(_squad(best=9), ALL_CHIPS, [6], "tag", season="2526")

    assert _chips(decisions) == [Chip.FREE_HIT]


def test_wildcard_if_blank_soon_after_double(fixtures):
    fixtures[6] = _double([CLUBS[3]])
    fixtures[8] = _blank({CLUBS[4]})

    decisions = decide_chips(_squad(), ALL_CHIPS, [6], "tag", season="2526")

    assert _chips(decisions) == [Chip.WILDCARD]


def test_chip_is_played_if_others_would_expire(fixtures):
    """There are four chips left for gameweeks 17, 18 and 19, so play one now."""
    decisions = decide_chips(_squad(), ALL_CHIPS, [17], "tag", season="2526")

    # triple captain is the first choice in a normal gameweek
    assert _chips(decisions) == [Chip.TRIPLE_CAPTAIN]


def test_no_free_hit_straight_after_another(fixtures):
    """A free hit in gameweek 19 rules out the second half's one in gameweek 20."""
    for gameweek in (19, 20, 21):
        fixtures[gameweek] = _blank({CLUBS[0], CLUBS[1]})

    decisions = decide_chips(
        _squad(), {Chip.FREE_HIT}, [19, 20, 21], "tag", season="2526"
    )

    chips = _chips(decisions)
    assert chips[0] is Chip.FREE_HIT
    assert chips[1] is not Chip.FREE_HIT
    assert chips[2] is Chip.FREE_HIT


@pytest.mark.parametrize(
    ("doubled", "chip"),
    [(CLUBS[:15], Chip.BENCH_BOOST), ([CLUBS[0]], Chip.TRIPLE_CAPTAIN)],
)
def test_new_squad_can_play_chip_in_first_gameweek(fixtures, doubled, chip):
    fixtures[4] = _double(doubled)
    decisions = decide_chips(
        _squad(), ALL_CHIPS, [4, 5], "tag", season="2526", is_new_squad=True
    )
    assert _chips(decisions) == [chip, None]


def test_new_squad_is_not_replaced_in_first_gameweek(fixtures):
    fixtures[4] = fixtures[5] = _blank({CLUBS[0], CLUBS[1]})
    decisions = decide_chips(
        _squad(), ALL_CHIPS, [4, 5], "tag", season="2526", is_new_squad=True
    )
    assert _chips(decisions) == [None, Chip.FREE_HIT]


def test_expiring_chips_with_new_squad(fixtures):
    """There are four chips to play in three gameweeks, but two can't be first."""
    decisions = decide_chips(
        _squad(), ALL_CHIPS, [17, 18, 19], "tag", season="2526", is_new_squad=True
    )
    assert _chips(decisions) == [Chip.TRIPLE_CAPTAIN, Chip.BENCH_BOOST, Chip.FREE_HIT]


def test_only_wildcard_expires_mid_season_before_2526(fixtures):
    """The other chips can wait until the end of the season."""
    decisions = decide_chips(_squad(), ALL_CHIPS, [17, 18, 19], "tag", season="2425")

    assert _chips(decisions) == [None, None, Chip.WILDCARD]


def test_chips_are_available_again_in_second_half(fixtures):
    """All the chips have been played, but there is a new set from gameweek 20."""
    decisions = decide_chips(_squad(), frozenset(), [19, 20], "tag", season="2526")

    assert decisions[0][1] is None
    assert "no chips left" in decisions[0][2]
    assert "no chips left" not in decisions[1][2]


class _Injured:
    def is_injured_or_suspended(self, season, current_gameweek, fixture_gameweek):  # noqa: ARG002
        return True


@pytest.mark.parametrize("second_goalkeeper", [_Injured(), None])
def test_unavailable_players_do_not_count_towards_eleven(
    fixtures, monkeypatch, second_goalkeeper
):
    """
    One goalkeeper has a blank, and the other is injured or unknown.

    No chip would be needed if the second goalkeeper was fit.
    """
    fixtures[4] = [_Fixture(CLUBS[1], CLUBS[18]), *_normal()[1:9]]
    monkeypatch.setattr(
        chip_timing,
        "get_player",
        lambda player_id, **k: second_goalkeeper if player_id == 1 else _Fit(),
    )

    decisions = decide_chips(_squad(), ALL_CHIPS, [4], "tag", season="2526")

    assert _chips(decisions) == [Chip.FREE_HIT]


NO_FREE_HIT = frozenset({Chip.WILDCARD, Chip.TRIPLE_CAPTAIN, Chip.BENCH_BOOST})


def test_wildcard_for_severe_blank_without_free_hit(fixtures):
    fixtures[4] = _blank(set(CLUBS[:6]))

    decisions = decide_chips(_squad(), NO_FREE_HIT, [4], "tag", season="2526")

    assert _chips(decisions) == [Chip.WILDCARD]


@pytest.mark.parametrize(("gameweek", "chip"), [(17, Chip.WILDCARD), (4, None)])
def test_wildcard_for_smaller_blank_only_if_expiring(fixtures, gameweek, chip):
    """
    Thirteen players are available but no goalkeepers, so it isn't a severe blank.

    In 2425 only the wildcard expires at gameweek 19, so the other chips can be saved.
    """
    fixtures[gameweek] = _blank({CLUBS[0]})

    decisions = decide_chips(_squad(), NO_FREE_HIT, [gameweek], "tag", season="2425")

    assert _chips(decisions) == [chip]


@pytest.mark.parametrize(
    ("gameweek_fixtures", "chip"),
    [
        (_blank({CLUBS[2]}), Chip.FREE_HIT),
        (_double([CLUBS[3]]), Chip.WILDCARD),
    ],
)
def test_expiring_chip_depends_on_gameweek(fixtures, gameweek_fixtures, chip):
    fixtures[17] = gameweek_fixtures

    decisions = decide_chips(_squad(), ALL_CHIPS, [17], "tag", season="2526")

    assert _chips(decisions) == [chip]


BOOSTS = frozenset({Chip.BENCH_BOOST, Chip.TRIPLE_CAPTAIN})


@pytest.mark.parametrize(
    ("available", "chip"),
    [
        (BOOSTS, Chip.BENCH_BOOST),
        (frozenset({Chip.WILDCARD}), Chip.WILDCARD),
        (frozenset({Chip.FREE_HIT}), Chip.FREE_HIT),
    ],
)
def test_last_chip_is_played_in_biggest_double(fixtures, available, chip):
    """One club has a double, but not the captain's, and there are no bigger ones."""
    fixtures[6] = _double([CLUBS[3]])

    decisions = decide_chips(_squad(), available, [6], "tag", season="2526")

    assert _chips(decisions) == [chip]


@pytest.mark.parametrize(
    "available", [BOOSTS, frozenset({Chip.WILDCARD}), frozenset({Chip.FREE_HIT})]
)
def test_last_chip_waits_for_bigger_double(fixtures, available):
    fixtures[6] = _double([CLUBS[3]])
    fixtures[10] = _double([CLUBS[3], CLUBS[4]])

    decisions = decide_chips(_squad(), available, [6], "tag", season="2526")

    assert _chips(decisions) == [None]


@pytest.mark.parametrize(
    "players",
    [
        [],
        [_Player(i, CLUBS[i], "DEF") for i in range(11)],
    ],
)
def test_cannot_field_eleven_without_goalkeeper(players):
    assert not can_field_eleven(players)


def test_full_squad_can_field_eleven():
    assert can_field_eleven(_squad().players)


def test_chip_gameweeks_uses_first_gameweek_for_each_chip():
    decisions = [
        (19, Chip.WILDCARD, ""),
        (20, Chip.WILDCARD, ""),
        (21, Chip.BENCH_BOOST, ""),
    ]

    assert gameweeks_from_decisions(decisions) == ChipGameweeks(
        wildcard=19, bench_boost=21
    )


# ------------------------------------------ which chips are available


def test_heuristic_keeps_chips_already_played(fixtures):
    fixtures[4] = _blank({CLUBS[0], CLUBS[1]})
    chips = ChipGameweeks(played=((2, Chip.WILDCARD),), heuristic=True)

    decided = rt._chips_by_heuristic(chips, _squad(), [3, 4, 5], "tag", season="2526")

    assert decided.free_hit == 4
    assert decided.wildcard == -1
    assert decided.played == chips.played
    assert decided.heuristic


@pytest.mark.parametrize(
    ("next_gameweek", "bench_boost", "free_hit"), [(4, 4, -1), (3, -1, 4)]
)
def test_heuristic_plays_chip_already_active(
    fixtures, monkeypatch, next_gameweek, bench_boost, free_hit
):
    """
    Only one chip can be played per gameweek, so no other chip can be used.

    It is only active in the next gameweek, not the first of a later window.
    """
    fixtures[4] = _blank({CLUBS[0], CLUBS[1]})
    monkeypatch.setattr(entry_chips, "next_gameweek", lambda: next_gameweek)
    fetcher = ChipFetcher(["freehit"], active="bboost")

    decided = rt._chips_by_heuristic(
        ChipGameweeks(heuristic=True),
        _squad(),
        [4, 5],
        "tag",
        season="2526",
        fetcher=fetcher,
    )

    assert decided.bench_boost == bench_boost
    assert decided.free_hit == free_hit
