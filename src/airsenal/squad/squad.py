"""
A squad of fifteen players, and the rules it has to obey.

Budget, squad size, players per position and the three-per-club limit are all
checked here.
"""

import copy
from collections import defaultdict
from dataclasses import dataclass

from sqlalchemy.orm import Session

from airsenal.core.logging import get_logger
from airsenal.db.models import Player
from airsenal.db.queries.gameweeks import next_gameweek
from airsenal.db.queries.players import get_player_from_api_id
from airsenal.db.queries.scores import get_playerscores_for_player_gameweek
from airsenal.db.session import get_session
from airsenal.game.enums import Position
from airsenal.game.scoring import SQUAD_SIZE
from airsenal.game.season import CURRENT_SEASON
from airsenal.remote.fpl_api import FPLDataFetcher, get_fetcher
from airsenal.squad.lineup import (
    choose_starting_eleven,
    formation_after,
    formation_of,
    is_formation_legal,
    pick_captains,
)
from airsenal.squad.player import (
    CandidatePlayer,
    SquadPlayer,
    bench_position,
)
from airsenal.squad.pricing import sell_price
from airsenal.squad.state import get_bank

logger = get_logger(__name__)

TOTAL_PER_POSITION: dict[str, int] = {
    Position.GK: 2,
    Position.DEF: 5,
    Position.MID: 5,
    Position.FWD: 3,
}


class SquadError(RuntimeError):
    """Something went wrong with a squad operation."""


@dataclass(frozen=True)
class SubWeights:
    """
    How much a substitute's predicted points count towards a squad's score.

    Outfield weights are ordered by bench position: first substitute, second,
    third.
    """

    gk: float = 0.03
    outfield: tuple[float, float, float] = (0.65, 0.3, 0.1)

    @classmethod
    def none(cls) -> "SubWeights":
        """Ignore the bench entirely."""
        return cls(gk=0.0, outfield=(0.0, 0.0, 0.0))

    @classmethod
    def full(cls) -> "SubWeights":
        """Count every substitute in full, which is what a bench boost does."""
        return cls(gk=1.0, outfield=(1.0, 1.0, 1.0))


class Squad:
    """Fifteen players, a budget, and the constraints they must satisfy."""

    def __init__(self, budget: int = 1000, season: str = CURRENT_SEASON) -> None:
        """Start with no players and, by default, £100M to spend."""
        self.players: list[SquadPlayer] = []
        self.budget = budget
        self.season = season
        self.num_position: dict[str, int] = dict.fromkeys(Position, 0)
        self.count_per_team: defaultdict[str, int] = defaultdict(int)

    def __repr__(self) -> str:
        """Return a concise representation without rendering to the console."""
        return f"Squad(players={len(self.players)}, budget={self.budget})"

    def copy(self) -> "Squad":
        """
        A copy whose players can be changed without changing this squad's.

        Each player is copied, but the predicted points it has looked up are
        shared with its copies: they only ever gain tags, from the database. Far
        cheaper than a deep copy, and a search makes one for every candidate squad.
        """
        new = Squad.__new__(Squad)
        new.players = [copy.copy(player) for player in self.players]
        new.budget = self.budget
        new.season = self.season
        new.num_position = dict(self.num_position)
        new.count_per_team = defaultdict(int, self.count_per_team)
        return new

    def is_complete(self) -> bool:
        """Whether the squad has its full complement of players."""
        return sum(self.num_position.values()) == SQUAD_SIZE

    def add_player(
        self,
        p: SquadPlayer | int | str | Player,
        price: int | None = None,
        gameweek: int | None = None,
        check_budget: bool = True,
        check_team: bool = True,
        dbsession: Session | None = None,
    ) -> bool:
        """
        Add a player, by name or by player_id.

        Without a `price`, the player's current price in the database is used.
        Returns False, adding nothing, if the player would break a squad rule.
        """
        gameweek = next_gameweek() if gameweek is None else gameweek
        if isinstance(p, int | str | Player):
            player: SquadPlayer = CandidatePlayer(
                p, gameweek, self.season, purchase_price=price, dbsession=dbsession
            )
        else:  # already a CandidatePlayer (or an equivalent test class)
            player = p
            player.season = self.season
            if price is not None:
                player.purchase_price = price

        if not Position.is_modelled(player.position):
            logger.warning(
                "Skipped adding %s: nothing here models the position %s - a "
                "manager, in a squad that has no place for one. Reduced squad "
                "budget by %s.",
                player,
                player.position,
                player.purchase_price,
            )
            self.budget -= player.purchase_price
            return True

        if not self.can_add(player, check_budget=check_budget, check_team=check_team):
            return False
        self.players.append(player)
        self.count_per_team[player.team] += 1
        self.num_position[player.position] += 1
        self.budget -= player.purchase_price
        return True

    def remove_player(
        self,
        player_id: int | str,
        price: int | None = None,
        gameweek: int | None = None,
        use_api: bool = False,
        dbsession: Session | None = None,
    ) -> bool:
        """
        Remove a player, crediting the squad with what they sell for.

        Without a `price`, the sale price is worked out from what the squad paid
        against the player's current price - from the API, or from the database
        if `use_api` is False or the API cannot be reached.
        """
        gameweek = next_gameweek() if gameweek is None else gameweek
        dbsession = get_session(dbsession)
        for p in self.players:
            if p.player_id == player_id:
                if price:
                    self.budget += price
                else:
                    self.budget += self.get_sell_price_for_player(
                        p,
                        use_api=use_api,
                        gameweek=gameweek,
                        dbsession=dbsession,
                    )
                self.num_position[p.position] -= 1
                self.count_per_team[p.team] -= 1
                self.players.remove(p)
                return True
        return False

    def get_player_from_id(self, player_id: int | str) -> SquadPlayer:
        for p in self.players:
            if p.player_id == player_id:
                return p
        msg = f"Player {player_id} not in squad"
        raise ValueError(msg)

    def get_sell_price_for_player(
        self,
        player: SquadPlayer | int,
        use_api: bool = False,
        gameweek: int | None = None,
        fetcher: FPLDataFetcher | None = None,
        dbsession: Session | None = None,
    ) -> int:
        """What one of this squad's players would sell for, this gameweek."""
        if isinstance(player, int):
            player = self.get_player_from_id(player)
        return sell_price(
            player,
            use_api=use_api,
            gameweek=gameweek,
            season=self.season,
            dbsession=dbsession,
            fetcher=fetcher,
        )

    def can_add(
        self, player: SquadPlayer, check_budget: bool = True, check_team: bool = True
    ) -> bool:
        """Whether `add_player` would add this player, without adding them."""
        return (
            self.check_no_duplicate_player(player)
            and self.check_num_in_position(player)
            and (not check_budget or self.check_cost(player))
            and (not check_team or self.check_num_per_team(player))
        )

    def check_no_duplicate_player(self, player: SquadPlayer) -> bool:
        """Whether the squad does not already contain this player."""
        return all(p.player_id != player.player_id for p in self.players)

    def check_num_in_position(self, player: SquadPlayer) -> bool:
        """Whether the squad has room for another player in this position."""
        position = player.position
        return self.num_position[position] < TOTAL_PER_POSITION[position]

    def check_num_per_team(self, player: SquadPlayer) -> bool:
        """Whether adding this player would keep the squad within 3 per club."""
        return (
            self.count_per_team[player.team] < 3
            and max(self.count_per_team.values()) < 4
        )

    def check_cost(self, player: SquadPlayer) -> bool:
        """Whether the squad can afford this player."""
        return player.purchase_price <= self.budget

    def total_points_for_starting_11(
        self,
        tag: str,
        gameweek: int,
        triple_captain: bool = False,
    ) -> float:
        """Sum of the starting eleven's predicted points."""
        total = 0.0
        for player in self.players:
            if player.is_starting:
                total += player.predicted_points[tag][gameweek]
                if player.is_captain:
                    total += player.predicted_points[tag][gameweek]
                    if triple_captain:
                        total += player.predicted_points[tag][gameweek]

        return total

    def total_points_for_subs(
        self,
        tag: str,
        gameweek: int,
        *,
        sub_weights: "SubWeights",
    ) -> float:
        """
        What the bench contributes to the squad's score for `gameweek`.

        Args:
            sub_weights: `SubWeights.full()` for a bench boost, `SubWeights.none()`
                for a bench that counts for nothing.
        """
        outfield_subs = [
            p
            for p in self.players
            if (not p.is_starting) and (p.position != Position.GK)
        ]
        outfield_subs = sorted(outfield_subs, key=bench_position)

        gk_sub = next(
            p
            for p in self.players
            if (not p.is_starting) and (p.position == Position.GK)
        )

        total: float = sub_weights.gk * gk_sub.predicted_points[tag][gameweek]

        for i, player in enumerate(outfield_subs):
            total += sub_weights.outfield[i] * player.predicted_points[tag][gameweek]

        return total

    def optimize_lineup(self, tag: str, gameweek: int) -> None:
        if not self.is_complete():
            names = ", ".join(str(p) for p in self.players)
            msg = (
                f"Squad is incomplete: {len(self.players)} of {SQUAD_SIZE} players "
                f"({names}), with {self.budget} in the bank"
            )
            raise RuntimeError(msg)

        for p in self.players:
            p.calc_predicted_points(tag)
        choose_starting_eleven(
            self.players,
            tag,
            gameweek,
            lambda: self.total_points_for_starting_11(tag, gameweek),
        )
        pick_captains(self.players, tag, gameweek)

    def get_expected_points(
        self,
        tag: str,
        gameweek: int,
        bench_boost: bool = False,
        triple_captain: bool = False,
    ) -> float:
        """Expected points for the starting eleven."""
        self.optimize_lineup(tag, gameweek)

        total_score = self.total_points_for_starting_11(
            tag,
            gameweek,
            triple_captain=triple_captain,
        )

        if bench_boost:
            total_score += self.total_points_for_subs(
                tag, gameweek, sub_weights=SubWeights.full()
            )

        return total_score

    def get_actual_points(
        self,
        gameweek: int,
        season: str,
        triple_captain: bool = False,
        bench_boost: bool = False,
    ) -> int:
        """The points this squad actually scored in a past gameweek."""
        total_points = 0
        # First pass: identify sub / captain / vice-captain changes and total the
        # starting eleven. Subs and the vice-captain are dealt with after that.

        need_vice_captain = False
        vice_captain_points = 0

        subs: list[SquadPlayer] = []
        need_sub = []
        for p in self.players:
            if p.is_starting or bench_boost:
                scores = get_playerscores_for_player_gameweek(
                    p.player_id, gameweek, season
                )
                minutes = sum(s.minutes for s in scores)
                if minutes > 0:
                    for score in scores:
                        total_points += score.points
                        if p.is_captain:
                            total_points += score.points
                            if triple_captain:
                                total_points += score.points
                        elif p.is_vice_captain:
                            vice_captain_points += score.points
                else:  # starting player didn't get any minutes
                    need_sub.append(p)
                    if p.is_captain:
                        need_vice_captain = True

            else:  # player not in our initial starting 11
                subs.append(p)

        ordered_subs = sorted(subs, key=bench_position)

        # now take account of possibility that captain didn't play
        if need_vice_captain:
            total_points += vice_captain_points
            if triple_captain:
                total_points += vice_captain_points
        # now take account of subs.
        # UNLESS bench_boost (in which case we've already counted subs points)
        if need_sub and not bench_boost:
            formation = formation_of(self.players)
            for p_out in need_sub:
                for p_in in ordered_subs:
                    after = formation_after(formation, p_out, p_in)
                    if not is_formation_legal(after):
                        continue
                    scores = get_playerscores_for_player_gameweek(
                        p_in.player_id, gameweek, season
                    )
                    minutes = sum(s.minutes for s in scores)
                    if minutes > 0:
                        for score in scores:
                            total_points += score.points
                        # only a substitute who actually played comes on, so the
                        # formation only changes here
                        formation = after
                        ordered_subs.remove(p_in)
                        break
        return total_points

    def sale_value(self, gameweek: int, use_api: bool) -> int:
        total_value = self.budget  # initialise total to amount in the bank
        for p in self.players:
            total_value += self.get_sell_price_for_player(
                p,
                use_api=use_api,
                gameweek=gameweek,
            )
        return total_value


def get_current_squad_from_api(
    *,
    gameweek: int | None = None,
    fpl_team_id: int,
    fetcher: FPLDataFetcher | None = None,
) -> Squad:
    """
    The entry's current squad and bank, from the FPL API.

    Requires the data fetcher to be logged in.
    """
    fetcher = fetcher if fetcher is not None else get_fetcher()
    gameweek = next_gameweek() if gameweek is None else gameweek
    picks = fetcher.get_current_picks(fpl_team_id)

    squad = Squad(season=CURRENT_SEASON)
    for p in picks.values():
        player = get_player_from_api_id(p["element"])
        if not player:
            continue
        squad.add_player(
            player,
            price=p["purchase_price"],
            gameweek=gameweek,
            check_budget=False,
            check_team=False,
        )
    squad.budget = get_bank(
        fpl_team_id=fpl_team_id, season=CURRENT_SEASON, fetcher=fetcher
    )

    return squad
