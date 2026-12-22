"""
Tests for the payload used to set the starting eleven, captain and bench order.

`build_lineup_payload` converts a squad to the format used by the API, and
`get_lineup_from_payload` does the opposite. Nothing here uses the network.
"""

import pytest
from sqlalchemy import select

from airsenal.apply import lineup as lineup_module
from airsenal.apply.lineup import build_lineup_payload, get_lineup_from_payload
from airsenal.core.lookup import ConfigError
from airsenal.db.models import Player
from airsenal.game.enums import Chip, Position
from airsenal.game.season import CURRENT_SEASON
from airsenal.squad.squad import Squad
from tests.conftest import session_scope

# The first 15 players in the dummy database are a legal squad: 0-1 GKP, 2-6 DEF, 7-11
# MID and 12-14 FWD. A 4-4-2 has one player from each position on the bench.
SQUAD_IDS = tuple(range(15))
BENCHED_IDS = (1, 6, 11, 14)


class FakePlayer:
    """A fake result from `get_player`, with only the ids."""

    def __init__(self, player_id, fpl_api_id):
        self.player_id = player_id
        self.fpl_api_id = fpl_api_id


@pytest.fixture
def api_ids(monkeypatch):
    """
    Give player_id N the FPL api id 100+N.

    They are the same in the dummy database, so using the wrong one in the payload
    wouldn't be noticed.
    """
    monkeypatch.setattr(
        lineup_module, "require_player", lambda pid: FakePlayer(pid, 100 + pid)
    )


def lineup_squad(dbsession, sub_positions=(0, 1, 2, 3), captain=0, vice_captain=2):
    """
    A complete squad with the lineup already chosen.

    `sub_positions` is the bench order of the players in `BENCHED_IDS`, including the
    reserve keeper.
    """
    squad = Squad(season=CURRENT_SEASON)
    for player_id in SQUAD_IDS:
        squad.add_player(
            player_id, check_budget=False, check_team=False, dbsession=dbsession
        )
    bench_order = dict(zip(BENCHED_IDS, sub_positions, strict=True))
    for player in squad.players:
        player.is_starting = player.player_id not in bench_order
        player.sub_position = bench_order.get(player.player_id)
        player.is_captain = player.player_id == captain
        player.is_vice_captain = player.player_id == vice_captain
    return squad


def built_picks(squad):
    """The players in the payload for a squad."""
    return build_lineup_payload(squad)["picks"]


def by_slot(payload):
    """The payload's entries by position slot."""
    return {entry["position"]: entry for entry in payload}


# ----------------------------------------------------------------- numbering ---


def test_payload_uses_each_slot_once(fill_players, api_ids):
    with session_scope() as ts:
        payload = built_picks(lineup_squad(ts))
    assert sorted(entry["position"] for entry in payload) == list(range(1, 16))


def test_starting_eleven_in_first_eleven_slots(fill_players, api_ids):
    """Slots 1-11 are the starting eleven, and 12-15 are the bench."""
    with session_scope() as ts:
        squad = lineup_squad(ts)
        starting = {p.player_id for p in squad.players if p.is_starting}
        payload = built_picks(squad)
    slots = by_slot(payload)
    assert {slots[slot]["element"] - 100 for slot in range(1, 12)} == starting


def test_starting_eleven_ordered_by_position(fill_players, api_ids):
    """The API needs the starting eleven in order from goalkeeper to forwards."""
    with session_scope() as ts:
        squad = lineup_squad(ts)
        position_of = {p.player_id: p.position for p in squad.players}
        payload = built_picks(squad)
    slots = by_slot(payload)
    positions = [position_of[slots[slot]["element"] - 100] for slot in range(1, 12)]
    assert positions == [
        Position.GKP,
        *[Position.DEF] * 4,
        *[Position.MID] * 4,
        *[Position.FWD] * 2,
    ]


def test_substitute_keeper_in_slot_twelve(fill_players, api_ids):
    """
    Slot 12 is always the reserve keeper, whatever the bench order.

    They can only replace the starting keeper, so are separate from the outfield subs.
    """
    with session_scope() as ts:
        # the keeper is last in the bench order, but is still in slot 12
        payload = build_lineup_payload(lineup_squad(ts, sub_positions=(3, 0, 1, 2)))[
            "picks"
        ]
    assert by_slot(payload)[12]["element"] == 101


def test_outfield_substitutes_ordered_by_sub_position(fill_players, api_ids):
    """
    Slots 13-15 are the outfield subs, in order of `sub_position`.

    `sub_position` includes the keeper, but there shouldn't be a gap in the slots.
    """
    with session_scope() as ts:
        # the keeper is second, so the outfield subs are 0, 2 and 3
        payload = build_lineup_payload(lineup_squad(ts, sub_positions=(1, 3, 0, 2)))[
            "picks"
        ]
    slots = by_slot(payload)
    assert [slots[slot]["element"] for slot in (13, 14, 15)] == [111, 114, 106]


def test_reversed_bench_order_reverses_slots(fill_players, api_ids):
    with session_scope() as ts:
        payload = build_lineup_payload(lineup_squad(ts, sub_positions=(0, 3, 2, 1)))[
            "picks"
        ]
    slots = by_slot(payload)
    assert [slots[slot]["element"] for slot in (13, 14, 15)] == [114, 111, 106]


# -------------------------------------------------------------------- fields ---


def test_payload_uses_fpl_api_ids(fill_players, api_ids):
    """The API doesn't use the player_id from our database."""
    with session_scope() as ts:
        payload = built_picks(lineup_squad(ts))
    assert {entry["element"] for entry in payload} == {100 + i for i in SQUAD_IDS}


def test_payload_has_one_captain_and_one_vice_captain(fill_players, api_ids):
    with session_scope() as ts:
        payload = build_lineup_payload(lineup_squad(ts, captain=3, vice_captain=8))[
            "picks"
        ]
    captains = [e["element"] for e in payload if e["is_captain"]]
    vice_captains = [e["element"] for e in payload if e["is_vice_captain"]]
    assert captains == [103]
    assert vice_captains == [108]


def test_player_without_api_id_raises(fill_players, monkeypatch):
    """A player with no api id can't be included in the payload."""
    monkeypatch.setattr(
        lineup_module, "require_player", lambda pid: FakePlayer(pid, None)
    )
    with session_scope() as ts, pytest.raises(ValueError, match="no FPL API ID"):
        built_picks(lineup_squad(ts))


def test_unordered_bench_raises(fill_players, api_ids):
    """The bench order is not known until `optimize_lineup` sets `sub_position`."""
    with session_scope() as ts:
        squad = lineup_squad(ts)
        for player in squad.players:
            player.sub_position = None
        with pytest.raises(RuntimeError, match="no bench position"):
            build_lineup_payload(squad)


# ------------------------------------------------------------- reading it back ---


def picks(player_ids=SQUAD_IDS):
    """The parts of a `get_lineup` response used by `get_lineup_from_payload`."""
    return {"picks": [{"element": 100 + player_id} for player_id in player_ids]}


@pytest.fixture
def api_id_lookup(monkeypatch):
    """Use the test database in `get_player_from_api_id`, with ids 100+player_id."""
    with session_scope() as ts:
        monkeypatch.setattr(
            lineup_module,
            "require_player_from_api_id",
            lambda api_id: ts.scalars(
                select(Player).where(Player.player_id == api_id - 100).limit(1)
            ).one(),
        )
        yield


def test_fifteen_picks_give_complete_squad(fill_players, api_id_lookup):
    squad = get_lineup_from_payload(picks())
    assert squad.is_complete()
    assert {p.player_id for p in squad.players} == set(SQUAD_IDS)


def test_too_few_picks_raises(fill_players, api_id_lookup):
    """Fourteen players is not a complete squad."""
    with pytest.raises(RuntimeError, match="Squad incomplete"):
        get_lineup_from_payload(picks(player_ids=SQUAD_IDS[:-1]))


def test_four_players_from_one_club(fill_players, api_id_lookup, monkeypatch):
    """This is allowed if a player moved to the club after they were bought."""
    monkeypatch.setattr(Squad, "check_num_per_team", lambda *a: False)
    assert get_lineup_from_payload(picks()).is_complete()


def test_lineup_needs_predictions_for_next_gameweek(monkeypatch):
    """Without them every player scores zero, so the lineup would be arbitrary."""
    monkeypatch.setattr(lineup_module, "next_gameweek", lambda: 5)
    monkeypatch.setattr(lineup_module, "get_latest_prediction_tag", lambda: "old")
    monkeypatch.setattr(
        lineup_module, "check_tag_valid", lambda _tag, gameweeks: gameweeks != [5]
    )

    def no_fetcher(*args):
        pytest.fail("Should stop before using the API")

    monkeypatch.setattr(lineup_module, "get_fetcher", no_fetcher)
    with pytest.raises(ConfigError, match="gameweek 5"):
        lineup_module.set_lineup(123, dry_run=True)


# ------------------------------------------------------------ playing a chip ---


@pytest.mark.parametrize(
    ("chip", "name"),
    [(None, None), (Chip.BENCH_BOOST, "bboost"), (Chip.TRIPLE_CAPTAIN, "3xc")],
)
def test_payload_has_api_name_for_chip(fill_players, api_ids, chip, name):
    with session_scope() as ts:
        payload = build_lineup_payload(lineup_squad(ts), chip)
    assert payload["chip"] == name
    assert set(payload) == {"chip", "picks"}


class ChipFetcher:
    """Records the lineup posted for an entry with one chip."""

    FPL_TEAM_ID = 123

    def __init__(self, name, status):
        self.lineup = {"chips": [{"name": name, "status_for_entry": status}]}
        self.posted = []

    def get_lineup(self):
        return self.lineup

    def post_lineup(self, payload):
        self.posted.append(payload)


@pytest.fixture
def set_with(fill_players, api_ids, monkeypatch):
    """Set the lineup with a suggested chip, without using the network."""

    def apply(chip, fetcher, answers=None):
        with session_scope() as ts:
            squad = lineup_squad(ts)
        monkeypatch.setattr(squad, "optimize_lineup", lambda *a: None)
        replies = iter(answers or [])
        for name, value in {
            "next_gameweek": lambda: 5,
            "get_latest_prediction_tag": lambda: "tag",
            "check_tag_valid": lambda *a: True,
            "get_fetcher": lambda *a: fetcher,
            "get_lineup_from_payload": lambda _: squad,
            "suggested_chip": lambda *a: chip,
            "print_lineup": lambda *a: None,
            "confirm": lambda *a, **k: next(replies),
        }.items():
            monkeypatch.setattr(lineup_module, name, value)
        lineup_module.set_lineup(123, skip_check=answers is None)
        return [payload["chip"] for payload in fetcher.posted]

    return apply


@pytest.mark.parametrize(
    ("chip", "name"), [(Chip.BENCH_BOOST, "bboost"), (Chip.TRIPLE_CAPTAIN, "3xc")]
)
def test_suggested_chip_posted_with_lineup(set_with, chip, name):
    assert set_with(chip, ChipFetcher(name, "available")) == [name]


def test_active_chip_kept_when_setting_lineup(set_with):
    """A chip the user activated on the website must not be cancelled."""
    fetcher = ChipFetcher("bboost", "active")
    assert set_with(None, fetcher, answers=[True]) == ["bboost"]


@pytest.mark.parametrize("status", ["played", "unavailable"])
def test_lineup_set_without_unavailable_chip(set_with, status):
    assert set_with(Chip.BENCH_BOOST, ChipFetcher("bboost", status)) == [None]


@pytest.mark.parametrize(
    ("answers", "posted"),
    [([True, True], ["3xc"]), ([True, False], [None]), ([False], [])],
)
def test_lineup_chip_confirmed_separately(set_with, answers, posted):
    """The user can set the lineup without playing the chip."""
    fetcher = ChipFetcher("3xc", "available")
    assert set_with(Chip.TRIPLE_CAPTAIN, fetcher, answers=answers) == posted
