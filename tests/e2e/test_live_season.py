"""
Updating the database, optimising and applying during a season.

Uses `FakeFPL` instead of the real API, to test what happens as gameweeks are played,
and when a request fails part of the way through.
"""

from types import SimpleNamespace

import pytest
from curl_cffi.requests.exceptions import ConnectionError, Timeout
from sqlalchemy import delete, func, select

from airsenal.apply import transfers as apply_transfers
from airsenal.core.caching import clear_query_caches
from airsenal.core.lookup import ConfigError
from airsenal.db import session as db_session
from airsenal.db.models import (
    Fixture,
    Player,
    PlayerAttributes,
    PlayerMapping,
    PlayerPrediction,
    PlayerScore,
    Result,
    Transaction,
)
from airsenal.db.session import configure_database, session_scope
from airsenal.entry import history
from airsenal.entry.history import get_squad_from_transactions
from airsenal.entry.state import get_bank, get_free_transfers
from airsenal.game.enums import Position
from airsenal.game.season import CURRENT_SEASON
from airsenal.ingest import player_attributes, player_risks, player_scores
from airsenal.ingest.init_db import fill_database
from airsenal.ingest.update import update_database
from airsenal.optimization import run_transfers
from airsenal.optimization.run_transfers import run_optimization
from airsenal.optimization.squad_optimizers import (
    GeneticAlgorithmConfig,
    GeneticSquadOptimizer,
)
from airsenal.optimization.transfer_optimizers import build_transfer_optimizer
from airsenal.pipeline import AIrsenalPipeline, PipelineSettings, StaleDatabase
from airsenal.remote import fpl_api, fpl_http
from airsenal.remote.errors import RemoteConnectionError, RemoteError
from airsenal.remote.fpl_api import FPLDataFetcher, get_fetcher
from tests.e2e.fake_fpl import N_TEAMS, TEAM_ID, FakeFPL


class Season:
    """A fake API, and a database that is kept up to date from it."""

    def __init__(self, monkeypatch, **kwargs):
        self.fpl = FakeFPL(**kwargs)
        self.monkeypatch = monkeypatch
        self.start_run()
        with session_scope() as session:
            assert fill_database(TEAM_ID, [CURRENT_SEASON], session)

    def start_run(self, logged_in=True):
        """Clear the caches, as they are only kept until a command finishes."""
        fetcher = FPLDataFetcher(TEAM_ID, auth=self.fpl.new_auth(logged_in))
        self.monkeypatch.setattr(fpl_api, "_fetcher_for", lambda _team_id: fetcher)
        clear_query_caches()

    def update(self):
        self.start_run()
        update_database(CURRENT_SEASON, True, TEAM_ID)


@pytest.fixture
def start_season(monkeypatch, tmp_path):
    """A function that creates a `Season`, with its own database."""
    # not `time.sleep` itself, as threads left by other tests would never pause
    monkeypatch.setattr(fpl_http, "time", SimpleNamespace(sleep=lambda _seconds: None))
    # these are downloaded from GitHub, and have none of the fake players
    for module in (player_attributes, player_scores):
        monkeypatch.setattr(module, "load_attributes_history", lambda _season: None)
    monkeypatch.setattr(player_risks, "load_risks_history", lambda _season: None)
    previous = db_session._db.connection_string
    configure_database(f"sqlite:///{tmp_path / 'season.db'}")
    yield lambda **kwargs: Season(monkeypatch, **kwargs)
    configure_database(previous)


def count(model, *where):
    with session_scope() as session:
        return session.scalar(select(func.count()).select_from(model).where(*where))


def player_with_api_id(session, api_id):
    return session.scalars(select(Player).where(Player.fpl_api_id == api_id)).one()


def api_ids(squad):
    with session_scope() as session:
        return {session.get(Player, p.player_id).fpl_api_id for p in squad.players}


def starting_bank(gameweek):
    """The money in the bank going into a gameweek, from the database."""
    with session_scope() as session:
        return get_squad_from_transactions(
            gameweek, fpl_team_id=TEAM_ID, dbsession=session
        ).budget


def squad_api_ids(gameweek):
    """The squad going into a gameweek, from the transactions in the database."""
    with session_scope() as session:
        squad = get_squad_from_transactions(
            gameweek, fpl_team_id=TEAM_ID, dbsession=session
        )
        return {session.get(Player, p.player_id).fpl_api_id for p in squad.players}


# ------------------------------------------------------------------- updating


def test_update_adds_each_gameweek(start_season):
    season = start_season()
    n_players = len(season.fpl.elements)
    assert count(Player) == n_players
    assert count(Result) == count(PlayerScore) == count(Transaction) == 0

    for n_played in (1, 2):
        season.fpl.play_gameweek()
        season.update()
        assert count(Result) == n_played * N_TEAMS / 2
        assert count(PlayerScore) == n_played * n_players
    assert count(Fixture) == N_TEAMS * (N_TEAMS - 1)
    assert squad_api_ids(3) == set(season.fpl.squad)


def test_updating_twice_changes_nothing(start_season):
    season = start_season(next_gameweek=3)
    season.update()
    models = (Player, PlayerAttributes, Fixture, Result, PlayerScore, Transaction)
    before = [count(m) for m in models]

    season.update()

    assert [count(m) for m in models] == before


def test_transfers_are_recorded(start_season):
    season = start_season(next_gameweek=2)
    sold = season.fpl.squad[3]
    season.fpl.make_transfer(sold, season.fpl.substitute_for(sold))
    season.fpl.play_gameweek()

    season.update()

    assert count(Transaction) == 15 + 2
    assert squad_api_ids(3) == set(season.fpl.squad)
    assert sold not in squad_api_ids(3)


def test_entry_that_starts_mid_season(start_season):
    season = start_season(next_gameweek=5, entry_start=3)

    season.update()

    with session_scope() as session:
        gameweeks = set(session.scalars(select(Transaction.gameweek)))
    assert gameweeks == {3}
    assert squad_api_ids(5) == set(season.fpl.squad)


# ---------------------------------------------------------------- new players


def test_new_player_with_alternative_names(start_season):
    """Their id is needed to save their other names, so must be created first."""
    season = start_season(next_gameweek=2)
    api_id = season.fpl.add_player("Diogo", "Dalot Teixeira", 1, Position.DEF)

    season.update()

    with session_scope() as session:
        player = player_with_api_id(session, api_id)
        names = session.scalars(
            select(PlayerMapping.alt_name).where(
                PlayerMapping.player_id == player.player_id
            )
        ).all()
        assert "Diogo Dalot" in names
        assert player.display_name == "Dalot Teixeira"
        assert player.opta_code == f"fake{api_id}"
        assert player.attributes


@pytest.mark.parametrize("known_opta_code", [True, False])
def test_new_player_with_same_name_as_another(start_season, known_opta_code):
    season = start_season(next_gameweek=2)
    old_id = season.fpl.squad[0]
    old = season.fpl.elements[old_id]
    if not known_opta_code:
        with session_scope() as session:
            player_with_api_id(session, old_id).opta_code = None
    new_id = season.fpl.add_player(
        old["first_name"], old["second_name"], 5, Position.FWD
    )

    season.update()

    with session_scope() as session:
        old_player = player_with_api_id(session, old_id)
        new_player = player_with_api_id(session, new_id)
        assert old_player.player_id != new_player.player_id
        assert old_player.opta_code == old["opta_code"]


def test_player_from_past_season_returns(start_season):
    """They keep their record, and can still be found by the name it had before."""
    season = start_season(next_gameweek=2)
    with session_scope() as session:
        session.add(Player(name="Old Name", opta_code="returning"))
    api_id = season.fpl.add_player(
        "New", "Name", 1, Position.MID, opta_code="returning"
    )

    season.update()

    with session_scope() as session:
        player = session.scalars(
            select(Player).where(Player.opta_code == "returning")
        ).one()
        assert (player.fpl_api_id, player.name) == (api_id, "New Name")
        assert session.scalars(
            select(PlayerMapping.player_id).where(PlayerMapping.alt_name == "Old Name")
        ).all() == [player.player_id]


def test_new_player_added_when_another_is_removed(start_season):
    """The API has as many players as before, but not the same ones."""
    season = start_season(next_gameweek=2)
    del season.fpl.elements[max(season.fpl.elements)]
    api_id = season.fpl.add_player("Late", "Signing", 1, Position.MID)
    # not the id of the player who was removed
    season.fpl.elements[api_id + 1] = {
        **season.fpl.elements.pop(api_id),
        "id": api_id + 1,
    }

    season.update()

    with session_scope() as session:
        assert player_with_api_id(session, api_id + 1).name == "Late Signing"


# ------------------------------------------------------------ failed requests


def test_interrupted_transfer_is_not_half_recorded(start_season, monkeypatch):
    season = start_season(next_gameweek=2)
    sold = season.fpl.squad[3]
    season.fpl.make_transfer(sold, season.fpl.substitute_for(sold))
    season.fpl.play_gameweek()
    add_transaction = history.add_transaction

    def interrupted(*args, in_or_out, **kwargs):
        if in_or_out == 1:
            raise KeyboardInterrupt
        add_transaction(*args, in_or_out=in_or_out, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(history, "add_transaction", interrupted)
        with pytest.raises(KeyboardInterrupt):
            season.update()
    assert count(Transaction) == 15

    season.update()

    assert squad_api_ids(3) == set(season.fpl.squad)


def test_half_recorded_transfer_is_completed(start_season):
    """
    Each half used to be saved separately, so some databases may have these.

    The player sold was always saved first.
    """
    season = start_season(next_gameweek=2)
    sold = season.fpl.squad[3]
    season.fpl.make_transfer(sold, season.fpl.substitute_for(sold))
    season.fpl.play_gameweek()
    season.update()
    with session_scope() as session:
        session.delete(
            session.scalars(
                select(Transaction).where(
                    Transaction.gameweek == 2, Transaction.bought_or_sold == 1
                )
            ).one()
        )

    season.update()

    assert count(Transaction) == 15 + 2
    assert squad_api_ids(3) == set(season.fpl.squad)


def test_initial_squad_is_recorded_all_at_once(start_season):
    season = start_season(next_gameweek=2)
    with session_scope() as session:
        session.execute(delete(Transaction))
    season.start_run()
    season.fpl.failures = {f"element-summary/{season.fpl.squad[7]}/": 503}

    with session_scope() as session:
        with pytest.raises(RemoteError):
            history.update_squad(fpl_team_id=TEAM_ID, dbsession=session)
        # check nothing was committed, rather than what this session would add
        session.rollback()

    assert count(Transaction) == 0


def test_failed_update_does_not_save_some_of_the_scores(start_season, monkeypatch):
    """
    Continuing after a failed update must not save the rows it had added so far.

    Once any player has a score in each match, the gameweek looks complete, so the
    other players' scores would never be added.
    """
    season = start_season(next_gameweek=2)
    season.fpl.play_gameweek()
    season.start_run()
    n_players = len(season.fpl.elements)
    pipeline = AIrsenalPipeline(
        settings=PipelineSettings(on_stale_database=StaleDatabase.CONTINUE)
    )
    # the attributes also use this, so skip them to fail while adding the scores
    season.fpl.failures = {f"element-summary/{max(season.fpl.elements)}/": 503}

    with session_scope() as session:
        pipeline._update_database(TEAM_ID, False, session)
        # as predicting does next
        session.commit()
    season.fpl.failures = {}
    assert count(PlayerScore) == n_players

    season.update()

    assert count(PlayerScore) == 2 * n_players


def test_failed_player_request_is_not_cached(start_season):
    season = start_season(next_gameweek=3)
    season.start_run()
    api_id = season.fpl.squad[0]
    season.fpl.failures = {"element-summary": 503}
    with pytest.raises(RemoteError):
        get_fetcher().get_gameweek_data_for_player(api_id)

    season.fpl.failures = {}

    assert set(get_fetcher().get_gameweek_data_for_player(api_id)) == {1, 2}


@pytest.mark.parametrize("failure", [503, ConnectionError("x"), Timeout("x")])
def test_update_after_api_was_unavailable(start_season, failure):
    season = start_season()
    season.fpl.play_gameweek()
    n_players = len(season.fpl.elements)
    for part in ("bootstrap", "fixtures", "element-summary", "picks", "transfers"):
        season.fpl.failures = {part: failure}
        with pytest.raises(RemoteError):
            season.update()

    season.fpl.failures = {}
    season.update()

    assert count(PlayerScore) == n_players
    assert squad_api_ids(2) == set(season.fpl.squad)


def test_unanswered_post_is_a_remote_error(start_season, monkeypatch):
    """The transfers may have been made, so say to check instead of trying again."""
    season = start_season(next_gameweek=2)
    attempts = []

    def post(url, **kwargs):
        attempts.append(url)
        msg = "x"
        raise Timeout(msg)

    monkeypatch.setattr(season.fpl, "post", post)
    with pytest.raises(RemoteConnectionError, match="may have been received"):
        get_fetcher().post_transfers({})
    assert len(attempts) == 1


# ------------------------------------------------- optimising, then applying


def predict(season, points):
    """Add predictions for the next gameweek, from points by player API id."""
    gameweek = season.fpl.next_gameweek
    tag = f"predictions {count(PlayerPrediction)}"
    with session_scope() as session:
        fixtures = session.scalars(
            select(Fixture).where(Fixture.gameweek == gameweek)
        ).all()
        for player in session.scalars(select(Player)).all():
            team = player.team(gameweek, CURRENT_SEASON)
            session.add(
                PlayerPrediction(
                    player=player,
                    fixture=next(
                        f for f in fixtures if team in (f.home_team, f.away_team)
                    ),
                    predicted_points=points.get(player.fpl_api_id, 2.0),
                    tag=tag,
                )
            )
    return tag


@pytest.fixture
def optimize(monkeypatch):
    """Predict points for each player by API id, and optimise the next gameweek."""
    monkeypatch.setattr(run_transfers, "post_webhook", lambda _payload: False)

    def run(season, points, logged_in=True):
        season.start_run(logged_in)
        return run_optimization(
            [season.fpl.next_gameweek],
            predict(season, points),
            fpl_team_id=TEAM_ID,
            optimizer=build_transfer_optimizer(
                "mcts",
                n_threads=1,  # so it does not fork, as other tests may have used jax
                max_expansions=200,
            ),
        )

    return run


@pytest.fixture
def dry_run(monkeypatch):
    """Apply the suggestions as a dry run, and return the payload and the result."""
    build = apply_transfers.build_transfer_payload

    def run(season, logged_in=True):
        payloads = []

        def record(*args):
            payloads.append(build(*args))
            return payloads[-1]

        season.start_run(logged_in)
        monkeypatch.setattr(apply_transfers, "build_transfer_payload", record)
        result = apply_transfers.make_transfers(TEAM_ID, dry_run=True)
        assert season.fpl.posts == []
        return (payloads[0] if payloads else None), result

    return run


@pytest.mark.parametrize("logged_in", [True, False])
def test_update_optimize_apply(start_season, optimize, dry_run, logged_in):
    """Without a login, the squad and its prices come from the database."""
    season = start_season(next_gameweek=2)
    season.fpl.play_gameweek()
    season.update()
    sold = season.fpl.squad[3]
    bought = season.fpl.substitute_for(sold)

    # the rest of the squad are better than their replacements, so are kept
    points = {**dict.fromkeys(season.fpl.squad, 3.0), bought: 12.0, sold: 0.0}
    optimize(season, points, logged_in)
    payload, applied = dry_run(season, logged_in)

    assert applied
    assert payload == {
        "chip": None,
        "entry": TEAM_ID,
        "event": 3,
        "transfers": [
            {
                "element_out": sold,
                "selling_price": 50,
                "element_in": bought,
                "purchase_price": 50,
            }
        ],
    }


def test_transfers_when_prices_differ(start_season, optimize, dry_run):
    """
    Purchase, selling and current prices are not mixed up.

    The player sold was bought for 50 and now costs 57, so sells for 53. With 3 in the
    bank, the best replacement is only affordable if they are sold for 57.
    """
    season = start_season(next_gameweek=3)
    sold = season.fpl.squad[3]
    affordable = season.fpl.substitute_for(sold)
    too_expensive = affordable + 1
    season.fpl.bank = 3
    season.fpl.change_price(sold, 7)
    season.fpl.change_price(affordable, 6)
    season.fpl.change_price(too_expensive, 7)
    season.update()

    points = {**dict.fromkeys(season.fpl.squad, 3.0), sold: 0.0}
    squad, _ = optimize(season, {**points, affordable: 9.0, too_expensive: 14.0})
    payload, _ = dry_run(season)

    assert squad.budget == 0
    assert payload["transfers"] == [
        {
            "element_out": sold,
            "selling_price": 53,
            "element_in": affordable,
            "purchase_price": 56,
        }
    ]


@pytest.mark.parametrize("logged_in", [True, False])
def test_price_drop_after_update(start_season, optimize, dry_run, logged_in):
    """
    The search uses selling prices from the API, not older ones in the database.

    The replacement is only affordable at the squad's old prices, unless another
    transfer pays for them. Without a login, the selling prices are calculated from the
    current prices in the API.
    """
    season = start_season(next_gameweek=3)
    season.fpl.bank = 0
    sold = season.fpl.squad[3]
    replacement = season.fpl.substitute_for(sold)
    points = {**dict.fromkeys(season.fpl.squad, 3.0), replacement: 12.0, sold: 0.0}
    # without a login the money in the bank is from the database
    in_bank = 0 if logged_in else starting_bank(3)
    season.fpl.change_price(replacement, in_bank)
    season.fpl.change_price(replacement + 1, -5)  # so that a transfer is possible
    season.update()
    for api_id in season.fpl.squad:
        season.fpl.change_price(api_id, -1)

    optimize(season, points, logged_in)
    payload, _ = dry_run(season, logged_in)

    spent = sum(t["purchase_price"] - t["selling_price"] for t in payload["transfers"])
    assert spent <= in_bank


@pytest.mark.parametrize(
    "failure", [503, ConnectionError("no network")], ids=["error", "no network"]
)
def test_optimize_without_api(start_season, optimize, failure):
    """If every API request fails, the squad and prices come from the database."""
    season = start_season(next_gameweek=3)
    sold = season.fpl.squad[3]
    season.fpl.change_price(sold, 7)
    season.update()
    in_bank = starting_bank(3)
    replacement = season.fpl.substitute_for(sold)
    season.fpl.failures = {"/api/": failure}

    points = {**dict.fromkeys(season.fpl.squad, 3.0), replacement: 12.0, sold: 0.0}
    squad, plan = optimize(season, points)

    assert len(plan.outcomes[0].players_in) == 1
    assert replacement in api_ids(squad)
    assert squad.budget == in_bank + 53 - 50


def test_rerun_without_transfers_replaces_suggestions(start_season, optimize, dry_run):
    season = start_season(next_gameweek=3)
    season.update()
    sold = season.fpl.squad[3]
    optimize(season, {season.fpl.substitute_for(sold): 12.0, sold: 0.0})
    assert dry_run(season)[1]

    optimize(season, dict.fromkeys(season.fpl.squad, 5.0))

    assert dry_run(season) == (None, None)


def test_suggestions_are_not_applied_in_next_gameweek(start_season, optimize, dry_run):
    season = start_season(next_gameweek=3)
    season.update()
    sold = season.fpl.squad[3]
    optimize(season, {season.fpl.substitute_for(sold): 12.0, sold: 0.0})
    season.fpl.play_gameweek()
    season.update()

    assert dry_run(season) == (None, None)


@pytest.fixture
def new_squad_suggested(start_season):
    """An entry created in gameweek 3, with a new squad suggested for it."""
    season = start_season(next_gameweek=3, entry_start=3)
    season.update()
    assert count(Transaction) == 0
    pipeline = AIrsenalPipeline(
        squad_optimizer=GeneticSquadOptimizer(
            GeneticAlgorithmConfig(
                population_size=20, n_generations=5, random_state=0, verbose=False
            )
        )
    )
    season.start_run()
    pipeline.optimize([3], predict(season, {}), TEAM_ID)
    return season


def test_new_entry_mid_season(new_squad_suggested, dry_run):
    season = new_squad_suggested

    payload, applied = dry_run(season)

    assert applied
    assert payload["chip"] is None
    players_out = {t["element_out"] for t in payload["transfers"]}
    players_in = {t["element_in"] for t in payload["transfers"]}
    assert players_out <= set(season.fpl.squad)
    assert not players_in & set(season.fpl.squad)
    assert len(players_out) == len(players_in) == len(payload["transfers"])
    for transfer in payload["transfers"]:
        out, in_ = (
            season.fpl.elements[transfer[key]] for key in ("element_out", "element_in")
        )
        assert out["element_type"] == in_["element_type"]


def test_new_squad_not_applied_to_entry_that_has_started(new_squad_suggested, dry_run):
    season = new_squad_suggested
    season.fpl.picks[2] = list(season.fpl.squad)

    with pytest.raises(ConfigError, match="already has one"):
        dry_run(season)


# ------------------------------------------------------------ without a login


@pytest.mark.parametrize("history_available", [True, False])
def test_free_transfers_without_login(start_season, history_available):
    """They are worked out from the entry's public history, or else the database."""
    season = start_season(next_gameweek=2)
    for n_transfers in (0, 1, 0):  # so has 2, then 2, then 3 for the next gameweek
        for sold in season.fpl.squad[:n_transfers]:
            season.fpl.make_transfer(sold, season.fpl.substitute_for(sold))
        season.fpl.play_gameweek()
    season.update()
    season.start_run(logged_in=False)
    if not history_available:
        season.fpl.failures = {"/history/": 503}

    assert get_free_transfers(5, fpl_team_id=TEAM_ID) == 3


def test_bank_without_login(start_season):
    season = start_season(next_gameweek=3)
    season.start_run(logged_in=False)

    assert get_bank(fpl_team_id=TEAM_ID) == season.fpl.bank
    assert get_bank(3, fpl_team_id=TEAM_ID) == season.fpl.bank
