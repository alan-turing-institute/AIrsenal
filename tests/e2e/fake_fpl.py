"""
A fake FPL API, for testing with a season that is being played.

`FakeFPL` replaces the HTTP session, so the real API client, its caches and its error
handling are all used. It has one entry, and `play_gameweek` moves on to the next
deadline.
"""

import json
import re
from datetime import UTC, datetime, timedelta

from curl_cffi.requests.exceptions import HTTPError

from airsenal.game.enums import Position
from airsenal.remote.fpl_auth import FPLAuth

TEAM_ID = 4242
N_TEAMS = 20
N_GAMEWEEKS = 38
ELEMENT_TYPES = {Position.GKP: 1, Position.DEF: 2, Position.MID: 3, Position.FWD: 4}
# The players in each team, which are enough for a legal squad and transfers.
TEAM_SHAPE = [
    Position.GKP,
    Position.DEF,
    Position.DEF,
    Position.MID,
    Position.MID,
    Position.FWD,
]
SQUAD_SHAPE = {Position.GKP: 2, Position.DEF: 5, Position.MID: 5, Position.FWD: 3}


class FakeResponse:
    def __init__(self, body, status_code=200):
        self.status_code = status_code
        self.text = body if isinstance(body, str) else json.dumps(body)
        self.content = self.text.encode()

    def raise_for_status(self):
        if self.status_code >= 400:
            msg = f"HTTP Error {self.status_code}"
            raise HTTPError(msg)


def _schedule():
    """Every team plays each of the others at home and away, once a gameweek."""
    teams = list(range(1, N_TEAMS + 1))
    first_half = []
    for _ in range(N_TEAMS - 1):
        half = N_TEAMS // 2
        first_half.append(list(zip(teams[:half], reversed(teams[half:]), strict=True)))
        teams = [teams[0], teams[-1], *teams[1:-1]]
    return first_half + [[(away, home) for home, away in gw] for gw in first_half]


class FakeFPL:
    """
    An HTTP session that answers like the FPL API.

    Set `failures` to make requests fail: each key is part of a URL, and the value is a
    status code to return or an exception to raise. Nothing is sent anywhere by a POST,
    but the payloads are kept in `posts`.
    """

    def __init__(self, next_gameweek=1, entry_start=1):
        self.now = datetime.now(UTC).replace(microsecond=0)
        self.next_gameweek = next_gameweek
        self.entry_start = entry_start
        self.failures = {}
        self.requests = []
        self.posts = []
        self.elements = {}
        self.transfers = []
        self.chips_played = {}
        self.bank = 10
        self.schedule = _schedule()
        for team in range(1, N_TEAMS + 1):
            for i, position in enumerate(TEAM_SHAPE):
                self.add_player(f"Team{team}", f"{position}{i}", team, position)
        self.squad = self._first_squad()
        self.purchase_prices = {e: self.elements[e]["now_cost"] for e in self.squad}
        self.picks = {gw: list(self.squad) for gw in range(entry_start, next_gameweek)}

    def new_auth(self, logged_in=True):
        auth = FPLAuth(session=self)
        auth.logged_in = logged_in
        # so that a test never asks for a password
        auth.login_failed = not logged_in
        self.logged_in = logged_in
        return auth

    # ----------------------------------------------------- changing the season

    def add_player(self, first_name, second_name, team, position, opta_code=None):
        """Add a player to the game, and return their API id."""
        api_id = max(self.elements, default=100) + 1
        self.elements[api_id] = {
            "id": api_id,
            "first_name": first_name,
            "second_name": second_name,
            "web_name": second_name,
            "opta_code": opta_code or f"fake{api_id}",
            "element_type": ELEMENT_TYPES[position],
            "team": team,
            "now_cost": 50,
            "cost_change_start": 0,
            "selected_by_percent": "10.0",
            "transfers_in": 5,
            "transfers_out": 2,
            "news": "",
            "chance_of_playing_next_round": None,
        }
        return api_id

    def change_price(self, api_id, change):
        self.elements[api_id]["now_cost"] += change
        self.elements[api_id]["cost_change_start"] += change

    def selling_price(self, api_id):
        """What the entry can sell a player for: they keep half of any rise."""
        bought, now = self.purchase_prices[api_id], self.elements[api_id]["now_cost"]
        return bought + (now - bought) // 2 if now > bought else now

    def make_transfer(self, element_out, element_in):
        """Make a transfer for the next gameweek, on the FPL website."""
        self.squad[self.squad.index(element_out)] = element_in
        self.purchase_prices[element_in] = self.elements[element_in]["now_cost"]
        self.transfers.append(
            {
                "event": self.next_gameweek,
                "element_out": element_out,
                "element_out_cost": self.selling_price(element_out),
                "element_in": element_in,
                "element_in_cost": self.elements[element_in]["now_cost"],
                "time": f"transfer {len(self.transfers)}",
            }
        )

    def play_gameweek(self):
        self.picks[self.next_gameweek] = list(self.squad)
        self.next_gameweek += 1

    def _first_squad(self):
        """The first legal squad, with one player from each team."""
        squad = []
        team = 1
        for position, count in SQUAD_SHAPE.items():
            for _ in range(count):
                squad.append(
                    next(
                        api_id
                        for api_id, p in self.elements.items()
                        if p["team"] == team
                        and p["element_type"] == ELEMENT_TYPES[position]
                    )
                )
                team += 1
        return squad

    def substitute_for(self, element_out):
        """A player who can replace this one, from a team not in the squad."""
        teams = {self.elements[e]["team"] for e in self.squad}
        return next(
            api_id
            for api_id, p in self.elements.items()
            if p["element_type"] == self.elements[element_out]["element_type"]
            and p["team"] not in teams
        )

    # ----------------------------------------------------------- the session

    def get(self, url, headers=None, params=None, **kwargs):  # noqa: ARG002
        self.requests.append(url)
        for part, failure in self.failures.items():
            if part in url:
                if isinstance(failure, Exception):
                    raise failure
                return FakeResponse("The game is being updated.", failure)
        path = url.split("/api/")[1]
        for pattern, answer in (
            (r"bootstrap-static/", self._summary),
            (r"fixtures/", self._fixtures),
            (r"regions/", lambda: [{"id": 1, "name": "England"}]),
            (r"element-summary/(\d+)/", self._history),
            (r"entry/\d+/event/(\d+)/picks/", self._picks),
            (r"entry/\d+/transfers/", self._transfers),
            (r"entry/\d+/history/", self._entry_history),
            (r"my-team/\d+/", self._my_team),
        ):
            if match := re.fullmatch(pattern, path):
                body = answer(*(int(group) for group in match.groups()))
                return FakeResponse(*((body,) if body is not None else ("", 404)))
        msg = f"FakeFPL has no {url}"
        raise AssertionError(msg)

    def post(self, url, json=None, headers=None, **kwargs):  # noqa: ARG002
        self.posts.append((url, json))
        return FakeResponse({})

    def _kickoff(self, gameweek):
        day = self.now + timedelta(days=1 + 7 * (gameweek - self.next_gameweek))
        return day.strftime("%Y-%m-%dT%H:%M:%SZ")

    def _summary(self):
        return {
            "total_players": 1000,
            "elements": list(self.elements.values()),
            "events": [
                {
                    "id": gameweek,
                    "deadline_time": self._kickoff(gameweek),
                    "finished": gameweek < self.next_gameweek,
                }
                for gameweek in range(1, N_GAMEWEEKS + 1)
            ],
        }

    def _fixtures(self):
        return [
            {
                "event": gameweek,
                "kickoff_time": self._kickoff(gameweek),
                "team_h": home,
                "team_a": away,
                "finished": gameweek < self.next_gameweek,
                "team_h_score": 1 if gameweek < self.next_gameweek else None,
                "team_a_score": 0 if gameweek < self.next_gameweek else None,
            }
            for gameweek, matches in enumerate(self.schedule, start=1)
            for home, away in matches
        ]

    def _history(self, api_id):
        player = self.elements[api_id]
        history = []
        for gameweek in range(1, self.next_gameweek):
            home, away = next(
                m for m in self.schedule[gameweek - 1] if player["team"] in m
            )
            at_home = player["team"] == home
            history.append(
                {
                    "round": gameweek,
                    "opponent_team": away if at_home else home,
                    "was_home": at_home,
                    "kickoff_time": self._kickoff(gameweek),
                    "value": player["now_cost"],
                    "transfers_balance": 0,
                    "selected": 100,
                    "transfers_in": 0,
                    "transfers_out": 0,
                    "goals_scored": 0,
                    "assists": 0,
                    "bonus": 0,
                    "total_points": 2,
                    "goals_conceded": int(not at_home),
                    "minutes": 90,
                }
            )
        return {"history": history}

    def _picks(self, gameweek):
        if gameweek not in self.picks:
            return None
        return {
            "active_chip": self.chips_played.get(gameweek),
            "picks": [{"element": e} for e in self.picks[gameweek]],
        }

    def _transfers(self):
        # Newest first, and only those for gameweeks where the deadline has passed.
        return [t for t in reversed(self.transfers) if t["event"] in self.picks]

    def _entry_history(self):
        return {
            "current": [
                {
                    "event": gameweek,
                    "bank": self.bank,
                    "event_transfers": sum(
                        t["event"] == gameweek for t in self.transfers
                    ),
                }
                for gameweek in self.picks
            ],
            "chips": [
                {"event": gameweek, "name": name}
                for gameweek, name in self.chips_played.items()
            ],
        }

    def _my_team(self):
        if not self.logged_in:
            return None
        return {
            "picks": [
                {
                    "element": e,
                    "position": i,
                    "purchase_price": self.purchase_prices[e],
                    "selling_price": self.selling_price(e),
                }
                for i, e in enumerate(self.squad, start=1)
            ],
            "chips": [
                {"name": name, "status_for_entry": "available"}
                for name in ("wildcard", "freehit", "bboost", "3xc")
            ],
            "transfers": {"limit": 1, "made": 0, "bank": self.bank},
        }
