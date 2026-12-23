"""
The classes used for players in a squad.

`CandidatePlayer` is a real player, with a price and predicted points. `DummyPlayer` is
a placeholder for a player that is not being optimised. A `SquadPlayer` can be either.
"""

import uuid
from collections.abc import Iterable
from typing import Any, Self

from sqlalchemy.orm import Session

from airsenal.db.models import Player
from airsenal.db.queries.gameweeks import next_gameweek
from airsenal.db.queries.players import require_player
from airsenal.db.queries.predictions import get_predicted_points_for_player
from airsenal.game.season import CURRENT_SEASON


class CandidatePlayer:
    """
    A real player that the optimizer can buy, keep or sell.

    This adds things needed by the optimizer to the database `Player`: their purchase
    price, predicted points in each gameweek, and place in the lineup.
    """

    def __init__(
        self,
        player: Player | str | int,
        gameweek: int | None = None,
        season: str = CURRENT_SEASON,
        purchase_price: int | None = None,
        dbsession: Session | None = None,
    ) -> None:
        """
        Initialize from a `Player`, a name or a player ID.

        Team, position and price are read from the player's attributes for
        `season` and `gameweek`.
        """
        gameweek = next_gameweek() if gameweek is None else gameweek
        self.dbsession = dbsession
        if isinstance(player, Player):
            pdata = player
        else:
            pdata = require_player(player, self.dbsession)
        self.player_id = pdata.player_id
        self.name = pdata.name
        self.display_name = pdata.display_name
        self.season = season
        team = pdata.team(gameweek, season)
        if team is None:
            msg = f"Player {self} has no team for season {season}, gameweek {gameweek}"
            raise ValueError(msg)
        self.team = team
        position = pdata.position(season)
        if position is None:
            msg = f"Player {self} has no position for season {season}"
            raise ValueError(msg)
        self.position = position
        if purchase_price is None:
            purchase_price = pdata.price(gameweek, season)
            if purchase_price is None:
                msg = f"{self} has no price for season {season}, gameweek {gameweek}"
                raise ValueError(msg)
        self.purchase_price = purchase_price
        # Only set if the FPL API was used to get it. If None, it is calculated.
        self.selling_price: int | None = None
        self.is_starting = True
        self.is_captain = False
        self.is_vice_captain = False
        self.predicted_points: dict[str, dict[int, float]] = {}
        self.sub_position: int | None = None

    def __str__(self) -> str:
        return self.display_name or self.name

    def __copy__(self) -> Self:
        """A shallow copy, faster than the default as squads are copied often."""
        new = object.__new__(type(self))
        new.__dict__.update(self.__dict__)
        return new

    def __getstate__(self) -> dict[str, Any]:
        """
        Remove the database session when pickling.

        A Session can't be pickled, but squads (which contain CandidatePlayers) need to
        be, for the transfer optimiser's multiprocessing queue and fastcopy.
        """
        state = self.__dict__.copy()
        state["dbsession"] = None
        return state

    def calc_predicted_points(self, tag: str) -> None:
        """Add this tag's predicted points for each gameweek to `predicted_points`."""
        if tag not in self.predicted_points:
            self.predicted_points[tag] = get_predicted_points_for_player(
                self.player_id, tag, season=self.season, dbsession=self.dbsession
            )


class CandidateCache:
    """
    A cache of candidate players, for searches that try each one in many squads.

    Creating a candidate is slow, as it uses all the player's attributes to get their
    team, position and price, and a search may need the same player thousands of times.
    Add a `copy.copy` of the candidate to a squad, not the candidate itself, as each
    squad needs its own lineup.
    """

    def __init__(self, gameweek: int, season: str) -> None:
        self.gameweek = gameweek
        self.season = season
        self._players: dict[int, CandidatePlayer] = {}

    @classmethod
    def reuse(
        cls, candidates: "CandidateCache | None", gameweek: int, season: str
    ) -> "CandidateCache":
        """`candidates` if it is for this gameweek and season, else a new cache."""
        if (
            candidates is not None
            and candidates.gameweek == gameweek
            and candidates.season == season
        ):
            return candidates
        return cls(gameweek, season)

    def get(self, player: "Player | SquadPlayer") -> "SquadPlayer":
        """
        The candidate for `player`, created the first time it is needed.

        If `player` is already a squad player it is returned unchanged.
        """
        if not isinstance(player, Player):
            return player
        candidate = self._players.get(player.player_id)
        if candidate is None:
            candidate = CandidatePlayer(player, self.gameweek, self.season)
            self._players[player.player_id] = candidate
        return candidate


class DummyPlayer:
    """A placeholder for a player that the optimizer is not choosing."""

    def __init__(
        self,
        gameweeks: Iterable[int],
        position: str,
        tag: str,
        purchase_price: int = 45,
        pts: float = 0,
    ) -> None:
        self.name = "DUMMY"
        self.display_name = "DUMMY"
        self.position = position
        self.purchase_price = purchase_price
        self.selling_price: int | None = None
        # a unique team, so a dummy never counts towards the three-per-club limit
        self.team = str(uuid.uuid4())
        self.pts = pts
        self.predicted_points: dict[str, dict[int, float]] = {
            tag: dict.fromkeys(gameweeks, self.pts)
        }
        # negative so it can never collide with a real (positive) player id
        self.player_id = -(uuid.uuid4().int % (2**31))
        self.is_starting = False
        self.is_captain = False
        self.is_vice_captain = False
        self.sub_position: int | None = None
        self.season = "DUMMY"

    def calc_predicted_points(self, tag: str) -> None:
        """Does nothing, as a dummy's points are set when it is created."""

    def __copy__(self) -> Self:
        """A shallow copy, faster than the default as squads are copied often."""
        new = object.__new__(type(self))
        new.__dict__.update(self.__dict__)
        return new


type SquadPlayer = CandidatePlayer | DummyPlayer


def bench_position(player: SquadPlayer) -> int:
    """
    A substitute's place in the bench order.

    Set by `order_substitutes`.
    """
    if player.sub_position is None:
        msg = f"{player} has no bench position - optimize the lineup first"
        raise RuntimeError(msg)
    return player.sub_position
