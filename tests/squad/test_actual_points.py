"""
Tests for the points a squad actually scored.

`airsenal replay` uses `Squad.get_actual_points` to calculate the total points.
"""

from dataclasses import dataclass

import pytest

from airsenal.game.season import CURRENT_SEASON
from airsenal.squad import squad as squad_module
from airsenal.squad.lineup import substitutes_used
from airsenal.squad.squad import Squad
from tests.conftest import session_scope

GAMEWEEK = 1

# positions in conftest are set by `i % 15`: 0-1 GKP, 2-6 DEF, 7-11 MID, 12-14 FWD
GKS = [0, 1]
DEFS = [2, 3, 4, 5, 6]
MIDS = [7, 8, 9, 10, 11]
FWDS = [12, 13, 14]


@dataclass
class FakeScore:
    minutes: int
    points: int


def build_squad(dbsession, starting, bench_order):
    """A squad with the given starting eleven and bench order."""
    squad = Squad(season=CURRENT_SEASON)
    for player_id in GKS + DEFS + MIDS + FWDS:
        squad.add_player(
            player_id, check_budget=False, check_team=False, dbsession=dbsession
        )
    for player in squad.players:
        player.is_starting = player.player_id in starting
        player.is_captain = False
        player.is_vice_captain = False
        player.sub_position = (
            bench_order.index(player.player_id)
            if player.player_id in bench_order
            else None
        )
    return squad


@pytest.fixture
def scores(monkeypatch):
    """Replace the database query in `get_actual_points`."""
    table: dict[int, list[FakeScore]] = {}

    def fake(player_id, gameweek, season):
        return table.get(player_id, [FakeScore(minutes=90, points=2)])

    monkeypatch.setattr(squad_module, "get_playerscores_for_player_gameweek", fake)
    return table


def test_substitutions_keep_valid_formation(fill_players, scores):
    """
    Each substitution must give a valid formation, after any previous substitutions.

    So a 5-4-1 can't go down to two defenders with a third substitution.
    """
    starting = [GKS[0], *DEFS, *MIDS[:4], FWDS[0]]  # 5-4-1
    # the substitute keeper is last, as they can't replace an outfield player
    bench = [MIDS[4], FWDS[1], FWDS[2], GKS[1]]

    with session_scope() as ts:
        squad = build_squad(ts, starting, bench)

    # three defenders don't play, and every substitute scores 5
    for player_id in DEFS[:3]:
        scores[player_id] = [FakeScore(minutes=0, points=0)]
    for player_id in bench:
        scores[player_id] = [FakeScore(minutes=90, points=5)]

    points = squad.get_actual_points(GAMEWEEK, CURRENT_SEASON)

    # 8 starters with 2 points each, and two valid substitutions with 5 each
    assert points == 8 * 2 + 2 * 5


def test_vice_captain_points_in_double_gameweek(fill_players, scores):
    """The vice-captain's points are doubled for both matches, not just the last."""
    starting = [GKS[0], *DEFS, *MIDS[:4], FWDS[0]]
    # the substitute keeper is last, as they can't replace an outfield player
    bench = [MIDS[4], FWDS[1], FWDS[2], GKS[1]]

    with session_scope() as ts:
        squad = build_squad(ts, starting, bench)

    captain = squad.get_player_from_id(MIDS[0])
    vice = squad.get_player_from_id(MIDS[1])
    captain.is_captain = True
    vice.is_vice_captain = True

    # the captain doesn't play, so the vice-captain gets double points instead
    scores[MIDS[0]] = [FakeScore(minutes=0, points=0)]
    scores[MIDS[1]] = [FakeScore(minutes=90, points=9), FakeScore(minutes=90, points=2)]
    # none of the substitutes play either, so the captain isn't replaced
    for player_id in bench:
        scores[player_id] = [FakeScore(minutes=0, points=0)]

    points = squad.get_actual_points(GAMEWEEK, CURRENT_SEASON)

    # 9 players with 2 points each, and double the vice-captain's 11 points
    assert points == 9 * 2 + 11 + 11


@pytest.mark.parametrize(
    ("absent", "expected"),
    [
        ([], []),
        # the first substitute who played comes on
        ([DEFS[0]], [MIDS[4]]),
        ([DEFS[0], MIDS[4]], [FWDS[1]]),
        # keepers can only replace each other
        ([GKS[0]], [GKS[1]]),
        ([GKS[0], GKS[1]], []),
    ],
)
def test_substitutes_used(fill_players, absent, expected):
    starting = [GKS[0], *DEFS, *MIDS[:4], FWDS[0]]  # 5-4-1
    with session_scope() as ts:
        squad = build_squad(ts, starting, [MIDS[4], FWDS[1], FWDS[2], GKS[1]])
    used = substitutes_used(squad.players, lambda p: p.player_id not in absent)
    assert [p.player_id for p in used] == expected
