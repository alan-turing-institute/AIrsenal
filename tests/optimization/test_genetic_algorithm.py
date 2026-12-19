"""The DEAP-based squad optimizer: its encoding, its constraints, and its output."""

from contextlib import contextmanager
from unittest.mock import Mock, patch

import pytest

from airsenal.optimization.squad_optimizers import GeneticAlgorithmConfig
from airsenal.optimization.squad_optimizers.genetic_algorithm import (
    SquadOpt,
    make_new_squad,
)
from airsenal.optimization.squad_score import SquadScoringConfig
from airsenal.squad.squad import SubWeights
from tests.conftest import past_data_session_scope

MODULE = "airsenal.optimization.squad_optimizers.genetic_algorithm"


@contextmanager
def arithmetic_squad_opt():
    """A SquadOpt whose fitness is arithmetic, so the real GA can run without a DB.

    Scoring a squad for real needs players in the database; the search itself
    does not care what the numbers mean, so a fitness of "sum of the chosen
    indices" exercises DEAP exactly as the real one does.
    """
    players = []
    for i in range(60):
        player = Mock()
        player.player_id = f"player_{i}"
        position = "GKP" if i < 10 else "DEF" if i < 30 else "MID" if i < 50 else "FWD"
        player.position = lambda season=None, pos=position: pos  # noqa: ARG005
        player.team = lambda season=None, gameweek=None, i=i: f"Team {i // 3}"  # noqa: ARG005
        player.price = lambda season=None, gameweek=None: 45  # noqa: ARG005
        players.append(player)

    with (
        patch(
            f"{MODULE}.list_players",
            side_effect=lambda position=None, **kwargs: [
                p for p in players if p.position() == position
            ],
        ),
        patch(
            f"{MODULE}.get_predicted_points_for_player",
            return_value={1: 5.0},
        ),
        patch.object(
            SquadOpt,
            "_evaluate_individual",
            lambda self, individual: (float(sum(individual)),),  # noqa: ARG005
        ),
    ):
        yield SquadOpt(
            gameweeks=[1],
            tag="test_tag",
            players_per_position={"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3},
            scoring=SquadScoringConfig(budget=1000, sub_weights=SubWeights()),
        )


def test_reporting_each_generation_does_not_change_the_search():
    """The per-generation loop must be the same search as one eaSimple call.

    Progress is reported by running the generations one at a time rather than
    handing DEAP the whole count. That is only worth doing if it changes nothing
    about the answer, so check it against the single call, same seed.
    """
    config = GeneticAlgorithmConfig(
        population_size=20, generations=10, random_state=42, verbose=False
    )

    with arithmetic_squad_opt() as optimizer:
        best_individual, best_fitness = optimizer.optimize(config)

        scores: list[float] = []
        reported_individual, reported_fitness = optimizer.optimize(
            config, on_generation=scores.append
        )

    assert list(reported_individual) == list(best_individual)
    assert reported_fitness == best_fitness

    # one report per generation, and the best score can only improve
    assert len(scores) == config.generations
    assert scores == sorted(scores)
    assert scores[-1] == best_fitness


def test_deap_class():
    """Basic test of DEAP optimization."""
    with patch(f"{MODULE}.list_players") as mock_list_players:
        mock_players = []
        for i in range(40):
            player = Mock()
            player.player_id = f"player_{i}"
            player.name = f"Player {i}"
            if i < 5:
                position = "GKP"
            elif i < 20:
                position = "DEF"
            elif i < 35:
                position = "MID"
            else:
                position = "FWD"
            player.position.return_value = position
            player.team.return_value = f"Team {i % 10}"
            player.price.return_value = 50  # £5.0m
            mock_players.append(player)

        def mock_list_players_side_effect(position=None, **kwargs):
            return [p for p in mock_players if p.position() == position]

        mock_list_players.side_effect = mock_list_players_side_effect

        with patch(f"{MODULE}.get_predicted_points_for_player") as mock_get_points:
            mock_get_points.return_value = {1: 5.0, 2: 4.0, 3: 6.0}

            optimizer = SquadOpt(
                gameweeks=[1, 2, 3],
                tag="test_tag",
                players_per_position={"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3},
                scoring=SquadScoringConfig(budget=1000, sub_weights=SubWeights()),
            )

            assert optimizer.gameweeks == [1, 2, 3]
            assert optimizer.tag == "test_tag"
            assert optimizer.scoring.budget == 1000
            assert optimizer.n_opt_players == 15


def test_deap_optimization_creates_valid_squad():
    """Test that DEAP optimization creates a valid squad that meets all constraints."""
    with patch(f"{MODULE}.list_players") as mock_list_players:
        # varying prices and teams, so the constraints bite
        mock_players = []
        for i in range(60):  # More players to give algorithm choice
            player = Mock()
            player.player_id = f"player_{i}"
            player.name = f"Player {i}"
            if i < 10:
                position = "GKP"
            elif i < 30:
                position = "DEF"
            elif i < 50:
                position = "MID"
            else:
                position = "FWD"

            # Create methods that can be called with or without parameters
            def make_position_func(pos):
                return lambda season=None: pos  # noqa: ARG005

            def make_team_func(team_name):
                return lambda season=None, gameweek=None: team_name  # noqa: ARG005

            def make_price_func(price):
                return lambda season=None, gameweek=None: price  # noqa: ARG005

            player.position = make_position_func(position)
            # Spread players across different teams (max 3 per team constraint)
            team_name = f"Team {i // 3}"
            player.team = make_team_func(team_name)

            # Vary prices - some expensive, some cheap
            if i % 10 == 0:
                price = 130  # £13.0m premium player
            elif i % 5 == 0:
                price = 80  # £8.0m mid-price player
            else:
                price = 45  # £4.5m budget player
            player.price = make_price_func(price)
            mock_players.append(player)

        def mock_list_players_side_effect(position=None, **kwargs):
            return [p for p in mock_players if p.position() == position]

        mock_list_players.side_effect = mock_list_players_side_effect

        with patch(f"{MODULE}.get_predicted_points_for_player") as mock_get_points:
            # Premium players get more points
            def mock_points_side_effect(player, tag, season=None, dbsession=None):
                if player.price() == 130:  # Premium players
                    return {1: 8.0, 2: 7.5, 3: 8.5}
                if player.price() == 80:  # Mid-price players
                    return {1: 5.5, 2: 5.0, 3: 6.0}
                # Budget players
                return {1: 3.0, 2: 2.5, 3: 3.5}

            mock_get_points.side_effect = mock_points_side_effect

            # Mock the _evaluate_individual method at the class level
            def mock_evaluate_individual(self, individual):
                # Check if individual is valid length
                if len(individual) != 15:
                    return (0.0,)

                # Check if all indices are valid
                for idx in individual:
                    if idx < 0 or idx >= len(self.players):
                        return (0.0,)

                # Get selected players
                selected_players = [self.players[int(idx)] for idx in individual]

                # Check position constraints
                position_counts = {"GKP": 0, "DEF": 0, "MID": 0, "FWD": 0}
                for player in selected_players:
                    position_counts[player.position()] += 1

                if (
                    position_counts["GKP"] != 2
                    or position_counts["DEF"] != 5
                    or position_counts["MID"] != 5
                    or position_counts["FWD"] != 3
                ):
                    return (0.0,)

                # Check budget constraint
                total_cost = sum(player.price() for player in selected_players)
                if total_cost > 1000:
                    return (0.0,)

                # Check team constraint (max 3 players per team)
                team_counts = {}
                for player in selected_players:
                    team = player.team()
                    team_counts[team] = team_counts.get(team, 0) + 1
                    if team_counts[team] > 3:
                        return (0.0,)

                # Check for duplicates
                player_ids = [p.player_id for p in selected_players]
                if len(player_ids) != len(set(player_ids)):
                    return (0.0,)

                # Calculate fitness based on predicted points
                total_points = 0.0
                for player in selected_players:
                    points_dict = mock_get_points.side_effect(player, "test_tag")
                    total_points += sum(points_dict.values())

                return (total_points,)

            with patch.object(
                SquadOpt, "_evaluate_individual", mock_evaluate_individual
            ):
                optimizer = SquadOpt(
                    gameweeks=[1, 2, 3],
                    tag="test_tag",
                    players_per_position={"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3},
                    scoring=SquadScoringConfig(
                        budget=1000,  # £100.0m
                        sub_weights=SubWeights(),
                    ),
                )

                # Run optimization with small parameters for fast test
                best_individual, best_fitness = optimizer.optimize(
                    GeneticAlgorithmConfig(
                        population_size=20,
                        generations=10,
                        verbose=False,
                        random_state=42,  # For reproducible results
                    )
                )

                # Verify optimization returns valid results
                assert best_individual is not None
                assert len(best_individual) == 15
                assert best_fitness > 0

                # Check that all indices are valid
                for idx in best_individual:
                    assert 0 <= idx < len(optimizer.players)

                # Verify selected players meet constraints by examining them directly
                selected_players = [
                    optimizer.players[int(idx)] for idx in best_individual
                ]

                # Check position constraints
                position_counts = {"GKP": 0, "DEF": 0, "MID": 0, "FWD": 0}
                for player in selected_players:
                    position_counts[player.position()] += 1

                assert position_counts["GKP"] == 2, "Should have exactly 2 goalkeepers"
                assert position_counts["DEF"] == 5, "Should have exactly 5 defenders"
                assert position_counts["MID"] == 5, "Should have exactly 5 midfielders"
                assert position_counts["FWD"] == 3, "Should have exactly 3 forwards"

                # Check budget constraint
                total_cost = sum(player.price() for player in selected_players)
                assert total_cost <= 1000, (
                    f"Total cost {total_cost} exceeds budget of 1000"
                )

                # Check team constraint (max 3 players per team)
                team_counts = {}
                for player in selected_players:
                    team = player.team()
                    team_counts[team] = team_counts.get(team, 0) + 1
                    assert team_counts[team] <= 3, f"Too many players from {team}"

                # Verify no duplicate players
                player_ids = [p.player_id for p in selected_players]
                assert len(player_ids) == len(set(player_ids)), (
                    "Squad contains duplicate players"
                )

                # Verify the optimization found a reasonable solution (non-zero fitness)
                assert best_fitness > 0, (
                    "Optimization should find a solution with positive fitness"
                )


def test_a_search_that_finds_no_legal_squad_says_so():
    """
    A budget no fifteen players fit into is reported where it is known.

    `make_new_squad` checks the squad it assembled is complete, and the error
    names the budget and how many players were found.
    """
    with (
        past_data_session_scope() as ts,
        pytest.raises(ValueError, match="found no legal squad") as excinfo,
    ):
        make_new_squad(
            [1],
            "dummy_tag",
            season="1819",
            ga_config=GeneticAlgorithmConfig(
                population_size=8, generations=2, random_state=1
            ),
            remove_zero=False,
            scoring=SquadScoringConfig(
                budget=100,  # £10.0m for fifteen players
                sub_weights=SubWeights(),
            ),
            dbsession=ts,
        )

    message = str(excinfo.value)
    assert "£10.0m" in message
    assert "of 15 players" in message


@pytest.mark.parametrize(
    ("root_gameweek", "expected"),
    [
        # a squad built from scratch has nothing earlier to be priced at
        (None, 5),
        # a wildcard part-way through a plan is priced at the plan's root
        (1, 1),
    ],
)
def test_the_root_gameweek_is_what_the_search_reads_prices_at(root_gameweek, expected):
    """
    `list_players` and every `add_player` go through it.

    Which players exist, what club they are at and what they cost all have to
    come from one gameweek, and it is the root of the search rather than the
    window being scored - see `optimization.protocols.TransferRequest`.
    """
    with arithmetic_squad_opt() as optimizer:
        rebuilt = SquadOpt(
            gameweeks=[5, 6],
            tag="test_tag",
            root_gameweek=root_gameweek,
            # the mocked predictions only cover gameweek 1, so the zero-point
            # filter has nothing to go on
            remove_zero=False,
            players_per_position=optimizer.players_per_position,
            scoring=optimizer.scoring,
        )

    assert rebuilt.root_gameweek == expected
    assert rebuilt.gameweeks == [5, 6]


def _players_with_points(points_by_position):
    """Mock players, 20 per position, each predicted `points_by_position[pos]`."""
    players = []
    for pos, points in points_by_position.items():
        for i in range(20):
            player = Mock()
            player.player_id = f"{pos}_{i}"
            player.position = lambda season=None, pos=pos: pos  # noqa: ARG005
            player.points = points
            players.append(player)
    return players


@pytest.mark.parametrize(
    "points_by_position",
    [
        {"GKP": 5.0, "DEF": 0.0, "MID": 5.0, "FWD": 5.0},
        {"GKP": 0.0, "DEF": 5.0, "MID": 0.0, "FWD": 5.0},
        {"GKP": 5.0, "DEF": 5.0, "MID": 5.0, "FWD": 0.0},
    ],
)
def test_each_position_keeps_its_own_players_when_another_has_no_points(
    points_by_position,
):
    """A position with no predicted points still fills its slots from its own."""
    players = _players_with_points(points_by_position)
    with (
        patch(
            f"{MODULE}.list_players",
            side_effect=lambda position=None, **kwargs: [
                p for p in players if p.position() == position
            ],
        ),
        patch(
            f"{MODULE}.get_predicted_points_for_player",
            side_effect=lambda player, *_args, **_kwargs: {1: player.points},
        ),
    ):
        optimizer = SquadOpt(
            gameweeks=[1],
            tag="test_tag",
            scoring=SquadScoringConfig(budget=1000, sub_weights=SubWeights()),
        )

    for pos in optimizer.positions:
        first, last = optimizer.position_idx[pos]
        block = optimizer.players[first : last + 1]
        assert len(block) == 20
        assert {p.position() for p in block} == {pos}


def test_players_with_no_points_are_dropped_where_enough_remain():
    """Only the players predicted to score are searched over."""
    players = _players_with_points({"GKP": 5.0, "DEF": 5.0, "MID": 5.0, "FWD": 5.0})
    for player in players[::2]:
        player.points = 0.0
    with (
        patch(
            f"{MODULE}.list_players",
            side_effect=lambda position=None, **kwargs: [
                p for p in players if p.position() == position
            ],
        ),
        patch(
            f"{MODULE}.get_predicted_points_for_player",
            side_effect=lambda player, *_args, **_kwargs: {1: player.points},
        ),
    ):
        optimizer = SquadOpt(
            gameweeks=[1],
            tag="test_tag",
            scoring=SquadScoringConfig(budget=1000, sub_weights=SubWeights()),
        )

    assert len(optimizer.players) == 40
    assert all(p.points > 0 for p in optimizer.players)
    for pos in optimizer.positions:
        first, last = optimizer.position_idx[pos]
        assert {p.position() for p in optimizer.players[first : last + 1]} == {pos}
