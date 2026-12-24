"""What was known about each player before each gameweek, for the weighted model."""

from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import groupby

import numpy as np
from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session

from airsenal.db.models import Fixture, PlayerAttributes, PlayerRisk, PlayerScore
from airsenal.db.queries.risks import INTERNATIONAL_DUTY, LOAN_INELIGIBLE
from airsenal.db.queries.scores import was_available
from airsenal.game.season import get_previous_season


@dataclass(frozen=True)
class MinutesFeatures:
    """Everything the model uses about a player, as it was known before `gameweek`."""

    gameweek: int
    season: str
    position: str
    price: int
    # of the cheapest player in their position, and the most expensive one at their team
    lowest_price: int
    highest_team_price: int
    # The FPL API's chance of playing and return gameweek, None if not given.
    chance: int | None
    return_gameweek: int | None
    news: str | None
    # Minutes in each match they were available for, at their current team, latest
    # first. `last_season` is the season before.
    this_season: np.ndarray
    last_season: np.ndarray
    # How many matches they have missed in a row this season while unavailable, without
    # playing since. Zero for a player who was available for their last match.
    n_missed: int
    n_yellow_cards: int

    @property
    def is_new(self) -> bool:
        """Whether they have no matches to go on."""
        return len(self.this_season) + len(self.last_season) == 0


@dataclass(frozen=True)
class _Matches:
    """One player's matches in one season, in order."""

    gameweek: np.ndarray
    team: np.ndarray
    minutes: np.ndarray
    yellow_cards: np.ndarray
    available: np.ndarray

    def minutes_at_team(self, team: str, before_gameweek: int | None) -> np.ndarray:
        """Minutes in matches they were available for, latest first."""
        used = self.available & (self.team == team)
        if before_gameweek is not None:
            used &= self.gameweek < before_gameweek
        return self.minutes[used][::-1]

    def n_missed(self, before_gameweek: int) -> int:
        """How many matches in a row they have just missed while unavailable."""
        missed = (~self.available & (self.minutes == 0))[
            self.gameweek < before_gameweek
        ][::-1]
        return len(missed) if missed.all() else int(missed.argmin())


@dataclass(frozen=True)
class _Attributes:
    """What the FPL API said about one player in one season, in order."""

    gameweek: np.ndarray
    rows: list[PlayerAttributes] = field(repr=False)

    def nearest(self, gameweek: int) -> PlayerAttributes:
        return self.rows[int(np.abs(self.gameweek - gameweek).argmin())]


_NO_MATCHES = _Matches(*(np.array([]) for _ in range(4)), np.array([], dtype=bool))


class MinutesHistory:
    """Every season in the database, up to but not including a gameweek."""

    def __init__(self, gameweek: int, season: str, dbsession: Session) -> None:
        self._matches = _load_matches(gameweek, season, dbsession)
        self._attributes = _load_attributes(gameweek, season, dbsession)
        # (player_id, season, gameweek) of absences that were known in advance
        self.known_absences = _load_known_absences(dbsession)
        self.first_season = min((s for _, s in self._matches), default=season)
        self._lowest_prices: dict[tuple[str, int, str], int] = {}
        self._highest_team_prices: dict[tuple[str, int, str, str], int] = {}
        for attributes in self._attributes.values():
            for row in attributes.rows:
                key = row.season, row.gameweek, row.position
                lowest = self._lowest_prices.get(key, row.price)
                self._lowest_prices[key] = min(row.price, lowest)
                highest = self._highest_team_prices.get((*key, row.team), row.price)
                self._highest_team_prices[*key, row.team] = max(row.price, highest)

    def features(self, player_id: int, gameweek: int, season: str) -> MinutesFeatures:
        """What was known when predicting from `gameweek`."""
        attributes = self._attributes[player_id, season]
        now = attributes.nearest(gameweek)
        prices_key = season, now.gameweek, now.position
        matches = self._matches.get((player_id, season), _NO_MATCHES)
        previous = self._matches.get(
            (player_id, get_previous_season(season)), _NO_MATCHES
        )
        return MinutesFeatures(
            gameweek=gameweek,
            season=season,
            position=str(now.position),
            price=now.price,
            lowest_price=self._lowest_prices[prices_key],
            highest_team_price=self._highest_team_prices[*prices_key, now.team],
            chance=now.chance_of_playing_next_round,
            return_gameweek=now.return_gameweek,
            news=now.news,
            this_season=matches.minutes_at_team(now.team, before_gameweek=gameweek),
            last_season=previous.minutes_at_team(now.team, before_gameweek=None),
            n_missed=matches.n_missed(before_gameweek=gameweek),
            n_yellow_cards=int(matches.yellow_cards[matches.gameweek < gameweek].sum()),
        )

    def is_in_fpl(self, player_id: int, season: str) -> bool:
        """Whether the player is in the FPL game, even if they have never played."""
        return (player_id, season) in self._attributes

    def past_predictions(
        self, n_gameweeks_ahead: int
    ) -> Iterator[tuple[MinutesFeatures, list[tuple[int, float]]]]:
        """
        What was known about each player before each gameweek, and what happened next.

        That is the (gameweek, minutes) of their matches in the `n_gameweeks_ahead` from
        then, without any absences that were known in advance.
        """
        for (player_id, season), matches in self._matches.items():
            if not self.is_in_fpl(player_id, season):
                continue
            played = [
                (int(gameweek), float(minutes))
                for gameweek, minutes in zip(
                    matches.gameweek, matches.minutes, strict=True
                )
                if (player_id, season, gameweek) not in self.known_absences
            ]
            for root_gameweek in range(1, int(matches.gameweek[-1]) + 1):
                later = [
                    (gameweek, minutes)
                    for gameweek, minutes in played
                    if 0 <= gameweek - root_gameweek < n_gameweeks_ahead
                ]
                if later:
                    yield self.features(player_id, root_gameweek, season), later

    def yellow_cards_per_minute(self) -> float:
        """Over every player and season."""
        minutes = sum(matches.minutes.sum() for matches in self._matches.values())
        cards = sum(matches.yellow_cards.sum() for matches in self._matches.values())
        return float(cards / minutes) if minutes else 0.0


def _load_matches(
    gameweek: int, season: str, dbsession: Session
) -> dict[tuple[int, str], _Matches]:
    rows = dbsession.execute(
        select(
            PlayerScore.player_id,
            Fixture.season,
            Fixture.gameweek,
            PlayerScore.player_team,
            PlayerScore.minutes,
            PlayerScore.yellow_cards,
            was_available(),
        )
        .join(Fixture, PlayerScore.fixture_id == Fixture.fixture_id)
        .where(
            Fixture.gameweek.is_not(None),
            or_(
                Fixture.season < season,
                and_(Fixture.season == season, Fixture.gameweek < gameweek),
            ),
        )
        .order_by(PlayerScore.player_id, Fixture.season, Fixture.gameweek, Fixture.date)
    )
    matches = {}
    for key, group in groupby(rows, key=lambda row: (row[0], row[1])):
        _, _, gameweeks, teams, minutes, yellow_cards, available = zip(
            *group, strict=True
        )
        matches[key] = _Matches(
            gameweek=np.array(gameweeks),
            team=np.array(teams),
            minutes=np.array(minutes, dtype=float),
            yellow_cards=np.array([cards or 0 for cards in yellow_cards]),
            available=np.array(available, dtype=bool),
        )
    return matches


def _load_attributes(
    gameweek: int, season: str, dbsession: Session
) -> dict[tuple[int, str], _Attributes]:
    """Including those for `gameweek`, which are known before it starts."""
    rows = dbsession.scalars(
        select(PlayerAttributes)
        .where(
            or_(
                PlayerAttributes.season < season,
                and_(
                    PlayerAttributes.season == season,
                    PlayerAttributes.gameweek <= gameweek,
                ),
            )
        )
        .order_by(
            PlayerAttributes.player_id,
            PlayerAttributes.season,
            PlayerAttributes.gameweek,
        )
    )
    attributes = {}
    for key, group in groupby(rows, key=lambda row: (row.player_id, row.season)):
        season_rows = list(group)
        attributes[key] = _Attributes(
            gameweek=np.array([row.gameweek for row in season_rows]), rows=season_rows
        )
    return attributes


def _load_known_absences(dbsession: Session) -> set[tuple[int, str, int]]:
    rows = dbsession.execute(
        select(PlayerRisk.player_id, PlayerRisk.season, PlayerRisk.gameweek).where(
            PlayerRisk.property.in_([INTERNATIONAL_DUTY, LOAN_INELIGIBLE])
        )
    )
    return {
        (player_id, season, gameweek)
        for player_id, season, gameweek in rows
        if gameweek is not None
    }
