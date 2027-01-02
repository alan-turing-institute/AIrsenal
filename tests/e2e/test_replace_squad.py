"""Tests for replacing a whole squad, as a wildcard or free hit does."""

import pytest

from airsenal.game.enums import Chip
from airsenal.optimization.moves import GameweekMove
from airsenal.optimization.protocols import SquadRequest, TransferRequest
from airsenal.optimization.squad_optimizers import (
    GeneticAlgorithmConfig,
    GeneticSquadOptimizer,
    MILPSquadOptimizer,
)
from airsenal.optimization.squad_score import (
    SquadScoringConfig,
    get_discounted_squad_score,
)
from airsenal.optimization.transfer_strategies.full_squad import FullSquadStrategy
from airsenal.squad.squad import SubWeights
from tests.e2e.conftest import FUTURE_GAMEWEEKS, RANDOM_POINTS_TAG, SEASON

BUDGET = 820
GAMEWEEK = FUTURE_GAMEWEEKS[0]
# how much each player's price has risen since they were bought
PRICE_RISE = 10

OPTIMIZERS = [
    MILPSquadOptimizer(),
    GeneticSquadOptimizer(
        GeneticAlgorithmConfig(population_size=50, n_generations=20, random_state=0)
    ),
]


@pytest.fixture(params=OPTIMIZERS, ids=["milp", "genetic"])
def optimizer(request):
    return request.param


@pytest.fixture
def risen_squad(random_predictions):
    """
    The best squad for `BUDGET`, all of whose prices have risen since they were bought.

    It is worth less than it would cost to buy, as only half of a rise is kept.
    """
    squad = MILPSquadOptimizer().optimize(
        SquadRequest(
            gameweeks=[GAMEWEEK],
            tag=RANDOM_POINTS_TAG,
            season=SEASON,
            scoring=SquadScoringConfig(budget=BUDGET),
            dbsession=random_predictions,
        )
    )
    for player in squad.players:
        player.purchase_price -= PRICE_RISE
    return squad


def replace_squad(squad, optimizer, chip=Chip.FREE_HIT):
    request = TransferRequest(
        move=GameweekMove(chip=chip),
        squad=squad,
        tag=RANDOM_POINTS_TAG,
        gameweeks=[GAMEWEEK],
        root_gameweek=GAMEWEEK,
        season=SEASON,
        n_iterations=50,
        squad_optimizer=optimizer,
    )
    return FullSquadStrategy().propose(request)


def score(squad):
    return get_discounted_squad_score(
        squad, [GAMEWEEK], RANDOM_POINTS_TAG, sub_weights=SubWeights()
    )


@pytest.mark.parametrize("chip", [Chip.WILDCARD, Chip.FREE_HIT])
def test_can_keep_every_player(risen_squad, optimizer, chip):
    """
    The current squad is always affordable, whatever has happened to its prices.

    Here it is also the best squad: any other costs more than `BUDGET` to buy, or
    scores less.
    """
    assert risen_squad.sale_value(GAMEWEEK) < sum(
        p.purchase_price + PRICE_RISE for p in risen_squad.players
    )

    proposal = replace_squad(risen_squad, optimizer, chip)

    assert proposal.players_in == []
    assert proposal.players_out == []
    assert proposal.squad.budget == risen_squad.budget


def test_bank_is_what_the_transfers_leave(risen_squad, optimizer):
    """The new squad's bank is the same as after making its transfers one by one."""
    risen_squad.budget += 40
    before = score(risen_squad)

    proposal = replace_squad(risen_squad, optimizer)

    assert proposal.players_in
    assert score(proposal.squad) > before
    transferred = risen_squad.copy()
    for player_id in proposal.players_out:
        assert transferred.remove_player(player_id, gameweek=GAMEWEEK)
    for player_id in proposal.players_in:
        assert transferred.add_player(player_id, gameweek=GAMEWEEK)
    assert proposal.squad.budget == transferred.budget >= 0


def test_kept_players_keep_their_prices(risen_squad, optimizer):
    """These are needed for their selling price if they are sold later in the plan."""
    risen_squad.budget += 40
    for player in risen_squad.players:
        player.selling_price = player.purchase_price + 1
    paid = {p.player_id: p.purchase_price for p in risen_squad.players}

    squad = replace_squad(risen_squad, optimizer, Chip.WILDCARD).squad

    kept = [p for p in squad.players if p.player_id in paid]
    assert kept
    assert all(p.purchase_price == paid[p.player_id] for p in kept)
    assert all(p.selling_price == p.purchase_price + 1 for p in kept)
    assert all(p.selling_price is None for p in squad.players if p not in kept)


def test_current_squad_is_not_changed(risen_squad, optimizer):
    """A free hit goes back to it afterwards."""
    risen_squad.budget += 40
    before = [(p.player_id, p.purchase_price) for p in risen_squad.players]
    bank = risen_squad.budget

    replace_squad(risen_squad, optimizer)

    assert sorted(before) == sorted(
        (p.player_id, p.purchase_price) for p in risen_squad.players
    )
    assert risen_squad.budget == bank
