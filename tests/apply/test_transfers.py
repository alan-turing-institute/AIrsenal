"""
Tests for the prices, bank and payload when applying transfers.

Nothing here uses the network: the payload is checked but never posted.
"""

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from airsenal.apply import transfers as transfers_module
from airsenal.apply.transfers import (
    bank_after_transfers,
    build_init_priced_transfers,
    build_transfer_payload,
    price_transfers,
    remove_duplicates,
    separate_transfers_in_or_out,
)
from airsenal.core.lookup import ConfigError
from airsenal.db.models import Base
from airsenal.game.enums import Chip
from airsenal.game.season import CURRENT_SEASON
from airsenal.optimization.moves import GameweekMove
from airsenal.optimization.persist import (
    fill_initial_suggestion_table,
    fill_suggestion_table,
)
from airsenal.optimization.plan import GameweekOutcome, Plan
from airsenal.remote.errors import RemoteError


class FakeFetcher:
    """The parts of FPLDataFetcher needed to build a payload."""

    def __init__(self, team_id=123):
        self.FPL_TEAM_ID = team_id

    def get_chips(self, fpl_team_id=None):  # noqa: ARG002
        return []


def priced(element_out, selling_price, element_in, purchase_price):
    return {
        "element_out": element_out,
        "selling_price": selling_price,
        "element_in": element_in,
        "purchase_price": purchase_price,
    }


# ------------------------------------------------------------------- money ---


def test_bank_increases_if_player_in_is_cheaper():
    transfers = [priced(1, 75, 2, 70)]
    assert bank_after_transfers(10, transfers) == 15


def test_bank_decreases_if_player_in_is_more_expensive():
    transfers = [priced(1, 60, 2, 70)]
    assert bank_after_transfers(10, transfers) == 0


def test_bank_includes_every_transfer():
    transfers = [priced(1, 75, 2, 70), priced(3, 50, 4, 65), priced(5, 100, 6, 90)]
    # +5, -15, +10
    assert bank_after_transfers(20, transfers) == 20


def test_bank_unchanged_without_transfers():
    assert bank_after_transfers(37, []) == 37


# -------------------------------------------------------------- duplicates ---


def test_remove_duplicates_removes_player_both_in_and_out():
    """Otherwise we would try to buy and sell the same player."""
    transfers_in = [{"element_in": 1}, {"element_in": 2}]
    transfers_out = [{"element_out": 2}, {"element_out": 3}]
    result_in, result_out = remove_duplicates(transfers_in, transfers_out)
    assert result_in == [{"element_in": 1}]
    assert result_out == [{"element_out": 3}]


def test_remove_duplicates_keeps_different_players():
    transfers_in = [{"element_in": 1}]
    transfers_out = [{"element_out": 2}]
    assert remove_duplicates(transfers_in, transfers_out) == (
        transfers_in,
        transfers_out,
    )


def test_remove_duplicates_with_all_players_the_same():
    same = [{"element_in": 1}, {"element_in": 2}]
    out = [{"element_out": 1}, {"element_out": 2}]
    assert remove_duplicates(same, out) == ([], [])


# ------------------------------------------------------------------ halves ---


def test_split_transfers_keep_prices():
    transfers = [priced(1, 75, 2, 70), priced(3, 50, 4, 65)]
    outs, ins = separate_transfers_in_or_out(transfers)
    assert outs == [
        {"element_out": 1, "selling_price": 75},
        {"element_out": 3, "selling_price": 50},
    ]
    assert ins == [
        {"element_in": 2, "purchase_price": 70},
        {"element_in": 4, "purchase_price": 65},
    ]


def test_split_transfers_keep_order():
    """The API pairs up players by their order, so the lists must match."""
    transfers = [priced(i, 50 + i, 100 + i, 40 + i) for i in range(5)]
    outs, ins = separate_transfers_in_or_out(transfers)
    assert len(outs) == len(ins) == len(transfers)
    for out, in_, original in zip(outs, ins, transfers, strict=True):
        assert out["element_out"] == original["element_out"]
        assert in_["element_in"] == original["element_in"]


# ----------------------------------------------------------------- payload ---


def test_payload_has_entry_and_gameweek():
    payload = build_transfer_payload([], None, 7, FakeFetcher(team_id=456))
    assert payload["entry"] == 456
    assert payload["event"] == 7


@pytest.mark.parametrize(
    ("chip", "name"),
    [(None, None), (Chip.WILDCARD, "wildcard"), (Chip.FREE_HIT, "freehit")],
)
def test_payload_matches_website(chip, name):
    """
    These are the only fields the FPL website sends.

    It doesn't have separate "wildcard" and "freehit" fields, and uses the name
    "freehit" rather than "free_hit".
    """
    assert build_transfer_payload([], chip, 7, FakeFetcher()) == {
        "chip": name,
        "entry": 123,
        "event": 7,
        "transfers": [],
    }


@pytest.mark.parametrize("chip", [Chip.BENCH_BOOST, Chip.TRIPLE_CAPTAIN])
def test_payload_rejects_lineup_chips(chip):
    with pytest.raises(ValueError, match="can't be played with transfers"):
        build_transfer_payload([], chip, 7, FakeFetcher())


def test_payload_transfers_unchanged():
    transfers = [priced(1, 75, 2, 70)]
    payload = build_transfer_payload(transfers, None, 7, FakeFetcher())
    assert payload["transfers"] == transfers


# ----------------------------------------------------------------- pricing ---


class FakePlayer:
    def __init__(self, player_id, fpl_api_id):
        self.player_id = player_id
        self.fpl_api_id = fpl_api_id


class PricingFetcher(FakeFetcher):
    """A fetcher with prices for the players being bought."""

    def __init__(self, now_costs):
        super().__init__()
        self._now_costs = now_costs

    def get_player_summary_data(self):
        return {api_id: {"now_cost": cost} for api_id, cost in self._now_costs.items()}


@pytest.fixture
def priced_world(monkeypatch):
    """player_id N has FPL api id 100+N, and sells for 50+N."""
    monkeypatch.setattr(
        transfers_module, "require_player", lambda pid: FakePlayer(pid, 100 + pid)
    )
    monkeypatch.setattr(transfers_module, "require_api_id", lambda p: p.fpl_api_id)
    monkeypatch.setattr(
        transfers_module,
        "get_sell_price",
        lambda _team, pid, **_kwargs: 50 + pid,
    )
    monkeypatch.setattr(transfers_module, "get_starting_squad", lambda **_k: None)
    return PricingFetcher({102: 70, 103: 70, 104: 80})


def test_price_transfers_pairs_players_out_and_in(priced_world):
    result = price_transfers([1, 3], [2, 4], priced_world)
    assert result == [
        {
            "element_out": 101,
            "selling_price": 51,
            "element_in": 102,
            "purchase_price": 70,
        },
        {
            "element_out": 103,
            "selling_price": 53,
            "element_in": 104,
            "purchase_price": 80,
        },
    ]


def test_price_transfers_uses_selling_price_not_current_price(priced_world):
    """
    You only get half of any increase in a player's price when you sell them.

    So the price of the player out must not be `now_cost`.
    """
    (transfer,) = price_transfers([1], [3], priced_world)
    assert transfer["selling_price"] == 51
    assert transfer["purchase_price"] == 70


def test_price_transfers_without_team_id_raises(priced_world):
    priced_world.FPL_TEAM_ID = None
    with pytest.raises(RuntimeError, match="FPL team ID not set"):
        price_transfers([1], [3], priced_world)


# --------------------------------------------------- the initial squad ---


class PicksFetcher(PricingFetcher):
    """A fetcher that also has the entry's current picks."""

    def __init__(self, now_costs, n_picks=15):
        super().__init__(now_costs)
        self._n_picks = n_picks

    def get_current_picks(self, fpl_team_id=None):  # noqa: ARG002
        return {
            200 + i: {"element": 200 + i, "selling_price": 50}
            for i in range(self._n_picks)
        }


def test_initial_squad_uses_suggestions_for_entry(monkeypatch, priced_world):
    """
    Only suggestions for this entry and the current season are used.

    The initial squad from a replay also has fifteen players in, for a dummy entry in
    a past season, so could be used by mistake.
    """
    asked = {}

    def fake_suggestions(*, season=None, fpl_team_id=None, **kwargs):
        asked.update(season=season, fpl_team_id=fpl_team_id)
        return [FakePlayer(i, 100 + i) for i in range(15)]

    monkeypatch.setattr(transfers_module, "get_transfer_suggestions", fake_suggestions)
    monkeypatch.setattr(transfers_module, "get_session", lambda: None)
    # sorting needs a database, and has its own tests
    monkeypatch.setattr(
        transfers_module,
        "pair_by_position",
        lambda outs, ins: [{**o, **i} for o, i in zip(outs, ins, strict=True)],
    )
    fetcher = PicksFetcher({100 + i: 50 for i in range(15)})

    build_init_priced_transfers(fpl_team_id=4321, fetcher=fetcher)

    assert asked == {"season": CURRENT_SEASON, "fpl_team_id": 4321}


# ------------------------------------------ where a sale price comes from ---


class OnePlayerSquad:
    season = CURRENT_SEASON

    def __init__(self, player_id):
        self.players = [FakePlayer(player_id, 100 + player_id)]


@pytest.fixture
def priced_by_api(monkeypatch):
    """The arguments used to get each selling price from the API."""
    calls = []

    def fake_entry_sell_price(player, **kwargs):
        calls.append({"player": player.player_id, **kwargs})
        return 55

    monkeypatch.setattr(transfers_module, "entry_sell_price", fake_entry_sell_price)
    return calls


def test_selling_price_matches_api(monkeypatch, priced_by_api):
    """
    Selling prices sent to the API must match its own prices.

    `entry_sell_price` only calculates them from the transactions table if the API is
    not available, as they will be wrong if the database is not up to date.
    """
    squad = OnePlayerSquad(player_id=7)
    monkeypatch.setattr(transfers_module, "get_starting_squad", lambda **_k: squad)
    monkeypatch.setattr(transfers_module, "next_gameweek", lambda *a, **k: 5)
    fetcher = FakeFetcher(team_id=123)

    assert transfers_module.get_sell_price(123, 7, fetcher=fetcher) == 55
    assert priced_by_api == [
        {"player": 7, "season": CURRENT_SEASON, "fetcher": fetcher}
    ]


def test_selling_price_uses_fetcher_for_entry(monkeypatch, priced_by_api):
    """Selling prices are different for each entry."""
    seen = {}
    squad = OnePlayerSquad(player_id=7)

    def fake_starting_squad(**kwargs):
        seen.update(kwargs)
        return squad

    monkeypatch.setattr(transfers_module, "get_starting_squad", fake_starting_squad)
    monkeypatch.setattr(transfers_module, "next_gameweek", lambda *a, **k: 5)
    fetcher = FakeFetcher(team_id=123)

    transfers_module.get_sell_price(123, 7, fetcher=fetcher)
    assert seen["fpl_team_id"] == 123
    assert seen["fetcher"] is fetcher


# -------------------------------------------------- which run is applied ---

TEAM_ID = 123
GAMEWEEK = 10


@pytest.fixture
def suggestions_db(monkeypatch):
    """An empty database, with gameweek 10 next."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    monkeypatch.setattr(transfers_module, "get_session", lambda: session)
    monkeypatch.setattr(transfers_module, "next_gameweek", lambda *a, **k: GAMEWEEK)
    yield session
    session.close()


def save_plan(dbsession, players_out=(), players_in=(), chip=None):
    outcome = GameweekOutcome(
        gameweek=GAMEWEEK,
        move=(
            GameweekMove(chip=chip)
            if chip in (Chip.WILDCARD, Chip.FREE_HIT)
            else GameweekMove(n_transfers=len(players_in), chip=chip)
        ),
        points=50.0,
        discount_factor=1.0,
        points_hit=0,
        free_transfers=1,
        players_in=tuple(players_in),
        players_out=tuple(players_out),
    )
    plan = Plan(root_gameweek=GAMEWEEK, outcomes=(outcome,))
    fill_suggestion_table(40.0, plan, CURRENT_SEASON, TEAM_ID, dbsession)


class NewSquad:
    players = tuple(FakePlayer(i, 100 + i) for i in range(15))

    def get_expected_points(self, *args):
        return 50.0


def save_new_squad(dbsession):
    fill_initial_suggestion_table(
        NewSquad(),
        tag="test",
        gameweek=GAMEWEEK,
        fpl_team_id=TEAM_ID,
        dbsession=dbsession,
    )


def test_no_transfers_replaces_earlier_suggestions(suggestions_db):
    """If the latest run suggests no transfers, an older run's must not be made."""
    save_plan(suggestions_db, players_out=[3], players_in=[103])
    suggested = transfers_module.get_suggested_transfers(TEAM_ID)
    assert (suggested.players_out, suggested.players_in) == ([3], [103])
    assert not suggested.is_new_squad

    save_plan(suggestions_db)
    assert transfers_module.get_suggested_transfers(TEAM_ID) is None
    assert transfers_module.make_transfers(TEAM_ID, dry_run=True) is None


def test_new_squad_not_applied_to_existing_entry(suggestions_db, monkeypatch):
    """This would replace all 15 players without a wildcard."""
    save_new_squad(suggestions_db)
    monkeypatch.setattr(transfers_module, "get_fetcher", FakeFetcher)
    monkeypatch.setattr(transfers_module, "get_entry_start_gameweek", lambda *a: 1)

    with pytest.raises(ConfigError, match="already has one"):
        transfers_module.make_transfers(TEAM_ID, dry_run=True)


def test_new_squad_applied_to_new_entry(suggestions_db, monkeypatch, priced_world):
    """An entry can start in any gameweek, and choose its whole squad for free."""
    save_new_squad(suggestions_db)
    fetcher = PicksFetcher({100 + i: 50 for i in range(15)})
    monkeypatch.setattr(transfers_module, "get_fetcher", lambda *a: fetcher)
    monkeypatch.setattr(
        transfers_module, "get_entry_start_gameweek", lambda *a: GAMEWEEK
    )
    monkeypatch.setattr(
        transfers_module,
        "pair_by_position",
        lambda outs, ins: [{**o, **i} for o, i in zip(outs, ins, strict=True)],
    )
    printed = []
    monkeypatch.setattr(
        transfers_module, "print_output", lambda *args: printed.append(args[2])
    )

    assert transfers_module.make_transfers(TEAM_ID, dry_run=True) is True
    assert len(printed[0]) == 15


# ------------------------------------------------- playing a chip ---


class ChipFetcher(PricingFetcher):
    """Records the transfers posted for an entry with one chip."""

    def __init__(self, name, status):
        super().__init__({103: 70})
        self.chip = {"name": name, "status_for_entry": status}
        self.posted = []

    def get_chips(self, fpl_team_id=None):  # noqa: ARG002
        return [self.chip]

    def post_transfers(self, payload):
        self.posted.append(payload)


@pytest.fixture
def make_with(suggestions_db, priced_world, monkeypatch):
    """Apply one transfer with a suggested chip, without using the network."""
    monkeypatch.setattr(transfers_module, "sorted_by_position", lambda t: t)
    monkeypatch.setattr(transfers_module, "get_bank", lambda **_k: 100)
    monkeypatch.setattr(transfers_module, "print_output", lambda *a: None)

    def apply(chip, fetcher, **kwargs):
        save_plan(suggestions_db, players_out=[1], players_in=[3], chip=chip)
        monkeypatch.setattr(transfers_module, "get_fetcher", lambda *a: fetcher)
        return transfers_module.make_transfers(TEAM_ID, **kwargs)

    return apply


@pytest.mark.parametrize(
    ("chip", "name"), [(Chip.WILDCARD, "wildcard"), (Chip.FREE_HIT, "freehit")]
)
def test_suggested_chip_posted_with_transfers(make_with, chip, name):
    fetcher = ChipFetcher(name, "available")
    assert make_with(chip, fetcher, skip_check=True) is True
    (payload,) = fetcher.posted
    assert payload["chip"] == name
    assert len(payload["transfers"]) == 1


def test_transfers_not_posted_if_chip_unavailable(make_with):
    """The transfers would cost a points hit without the chip."""
    fetcher = ChipFetcher("wildcard", "played")
    with pytest.raises(ConfigError, match="wildcard is not available"):
        make_with(Chip.WILDCARD, fetcher, skip_check=True)
    assert fetcher.posted == []


def test_active_wildcard_kept_when_making_transfers(make_with):
    fetcher = ChipFetcher("wildcard", "active")
    make_with(None, fetcher, skip_check=True)
    assert fetcher.posted[0]["chip"] == "wildcard"


def test_lineup_chip_not_posted_with_transfers(make_with):
    fetcher = ChipFetcher("bboost", "available")
    make_with(Chip.BENCH_BOOST, fetcher, skip_check=True)
    assert fetcher.posted[0]["chip"] is None


def test_chips_only_optional_in_dry_run(make_with, monkeypatch):
    """A dry run works without logging in, but posting needs to check the chips."""

    def logged_out(self, fpl_team_id=None):
        msg = "log in"
        raise RemoteError(msg)

    monkeypatch.setattr(ChipFetcher, "get_chips", logged_out)
    fetcher = ChipFetcher("wildcard", "available")
    assert make_with(Chip.WILDCARD, fetcher, dry_run=True) is True
    with pytest.raises(RemoteError):
        make_with(Chip.WILDCARD, fetcher, skip_check=True)
    assert fetcher.posted == []
