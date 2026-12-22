"""
Tests for pickling squads and players.

The transfer optimizer sends Squads to worker processes, and copies them with
`core.copy.fastcopy`. Both of these use pickle, which doesn't work with SQLAlchemy
Sessions, so a Squad and its players must not have one.
"""

import pickle

from sqlalchemy.orm import Session

from airsenal.core.copy import fastcopy
from airsenal.squad.player import CandidatePlayer
from airsenal.squad.squad import Squad
from tests.conftest import session_scope


def _session_attributes(obj, seen=None, path="squad"):
    """Find any Sessions in obj, or in the objects it contains."""
    seen = seen if seen is not None else set()
    if id(obj) in seen:
        return []
    seen.add(id(obj))

    found = []
    if isinstance(obj, Session):
        return [path]
    if isinstance(obj, list | tuple):
        for i, item in enumerate(obj):
            found.extend(_session_attributes(item, seen, f"{path}[{i}]"))
    elif hasattr(obj, "__dict__"):
        for name, value in vars(obj).items():
            found.extend(_session_attributes(value, seen, f"{path}.{name}"))
    return found


def test_empty_squad_is_picklable():
    squad = Squad()
    assert pickle.loads(pickle.dumps(squad)).budget == squad.budget


def test_empty_squad_survives_fastcopy():
    squad = Squad()
    assert fastcopy(squad).budget == squad.budget


def test_squad_with_players_is_picklable(fill_players):
    """
    There must not be a Session in a Squad or its players.

    The optimizer sends Squads with CandidatePlayers to its workers.
    """
    with session_scope() as ts:
        squad = Squad()
        added = sum(bool(squad.add_player(i, dbsession=ts)) for i in range(20))
        assert added > 0, "could not build a squad to pickle"

        restored = pickle.loads(pickle.dumps(squad))
        assert len(restored.players) == len(squad.players)
        assert _session_attributes(restored) == []


def test_candidate_player_built_with_a_session_is_still_picklable(fill_players):
    """
    A CandidatePlayer with a Session can still be pickled.

    Players can be given a session when they are created, to look up their details. It
    is removed when they are pickled, so that the transfer optimizer can send Squads to
    its workers.
    """
    with session_scope() as ts:
        player = CandidatePlayer(1, dbsession=ts)
        assert player.dbsession is ts

        restored = pickle.loads(pickle.dumps(player))
        assert restored.player_id == player.player_id
        assert restored.dbsession is None
        assert _session_attributes(restored) == []


def test_add_player_does_not_put_a_session_in_the_squad(fill_players):
    """
    A Squad must not have a session after it is pickled.

    This includes when `Squad.add_player` is given one.
    """
    with session_scope() as ts:
        squad = Squad()
        assert squad.add_player(1, dbsession=ts)

    assert (
        squad.players[0].dbsession is None
        or _session_attributes(pickle.loads(pickle.dumps(squad))) == []
    )
