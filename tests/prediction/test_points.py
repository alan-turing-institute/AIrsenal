"""
Tests for the expected points from each component.

Each component calculates expected points for one type of event, such as clean sheets,
goals or cards. The averages for bonus, saves and cards are set directly here, and
test_point_components.py tests fitting them.
"""

import pandas as pd
import pytest

from airsenal.prediction.point_components import (
    BonusComponent,
    CardComponent,
    DefConComponent,
    SaveComponent,
    get_attacking_points,
    get_defending_points,
)
from airsenal.prediction.point_components.empirical_bayes import FittedMeans
from airsenal.prediction.protocols import ComponentRequest


def request(player_id=1, position="MID", minutes=90):
    """A request with only what is needed for the fitted components."""
    return ComponentRequest(
        player_id=player_id,
        position=position,
        minutes=minutes,
        team_score_probability={0: 1.0},
        team_concede_probability={0: 1.0},
        prob_score=0.0,
        prob_assist=0.0,
    )


def test_defending_points_0_conceded():
    """Defenders and keepers get clean sheet points if they play 60 minutes of a 0-0."""
    assert get_defending_points("FWD", 90, {0: 1.0}) == 0
    assert get_defending_points("MID", 90, {0: 1.0}) == 1
    assert get_defending_points("DEF", 90, {0: 1.0}) == 4
    assert get_defending_points("GKP", 90, {0: 1.0}) == 4
    for pos in ["FWD", "MID", "DEF", "GKP"]:
        assert get_defending_points(pos, 59, {0: 1.0}) == 0


def test_defending_points_2_conceded():
    """Defenders and keepers lose a point for two goals conceded."""
    concede_probs = {0: 0.0, 1: 0.0, 2: 1.0}
    assert get_defending_points("FWD", 90, concede_probs) == 0
    assert get_defending_points("MID", 90, concede_probs) == 0
    assert get_defending_points("DEF", 90, concede_probs) == -1
    assert get_defending_points("GKP", 90, concede_probs) == -1
    for pos in ["DEF", "GKP"]:
        assert get_defending_points(pos, 60, concede_probs) == -2 / 3


def test_defending_points_4_conceded():
    """Defenders and keepers lose two points for four goals conceded."""
    concede_probs = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 1.0}
    assert get_defending_points("FWD", 90, concede_probs) == 0
    assert get_defending_points("MID", 90, concede_probs) == 0
    assert get_defending_points("DEF", 90, concede_probs) == -2
    assert get_defending_points("GKP", 90, concede_probs) == -2
    for pos in ["DEF", "GKP"]:
        assert get_defending_points(pos, 60, concede_probs) == -4 / 3


def test_attacking_points_0_0():
    """No one gets attacking points in a 0-0."""
    team_score_prob = {0: 1.0}
    player_probs = {"prob_score": 1.0, "prob_assist": 0.0, "prob_neither": 0.0}
    assert get_attacking_points("FWD", 90, team_score_prob, player_probs) == 0
    assert get_attacking_points("MID", 90, team_score_prob, player_probs) == 0
    assert get_attacking_points("DEF", 90, team_score_prob, player_probs) == 0
    assert get_attacking_points("GKP", 90, team_score_prob, player_probs) == 0


def test_attacking_points_1_0_top_scorer():
    """
    A player who is certain to score gets the points for a goal in their position.

    This is 4 for forwards, 5 for midfielders, 6 for defenders and 10 for goalkeepers.
    """
    team_score_prob = {0: 0.0, 1: 1.0}
    player_probs = {"prob_score": 1.0, "prob_assist": 0.0, "prob_neither": 0.0}
    assert get_attacking_points("FWD", 90, team_score_prob, player_probs) == 4
    assert get_attacking_points("MID", 90, team_score_prob, player_probs) == 5
    assert get_attacking_points("DEF", 90, team_score_prob, player_probs) == 6
    assert get_attacking_points("GKP", 90, team_score_prob, player_probs) == 10

    # play 45 mins - 50% chance that goal was scored while they were playing
    assert get_attacking_points("FWD", 45, team_score_prob, player_probs) == 2
    assert get_attacking_points("MID", 45, team_score_prob, player_probs) == 2.5
    assert get_attacking_points("DEF", 45, team_score_prob, player_probs) == 3
    assert get_attacking_points("GKP", 45, team_score_prob, player_probs) == 5


def test_attacking_points_1_0_top_assister():
    """Every position gets 3 points for an assist."""
    team_score_prob = {0: 0.0, 1: 1.0}
    player_probs = {"prob_score": 0.0, "prob_assist": 1.0, "prob_neither": 0.0}
    assert get_attacking_points("FWD", 90, team_score_prob, player_probs) == 3
    assert get_attacking_points("MID", 90, team_score_prob, player_probs) == 3
    assert get_attacking_points("DEF", 90, team_score_prob, player_probs) == 3
    assert get_attacking_points("GKP", 90, team_score_prob, player_probs) == 3

    # play 45 mins - 50% chance that goal was scored while they were playing
    assert get_attacking_points("FWD", 45, team_score_prob, player_probs) == 1.5
    assert get_attacking_points("MID", 45, team_score_prob, player_probs) == 1.5
    assert get_attacking_points("DEF", 45, team_score_prob, player_probs) == 1.5
    assert get_attacking_points("GKP", 45, team_score_prob, player_probs) == 1.5


def test_bonus_component():
    """Expected bonus points are the fitted average."""
    component = BonusComponent()
    component.fitted = (
        FittedMeans(pd.Series({1: 1, 2: 2}), pd.Series({"MID": 0.3, "FWD": 0.4})),
        FittedMeans(pd.Series({1: 0.5, 2: 0.25}), pd.Series({"MID": 0.1})),
    )

    # 90 mins - use the full-match average
    assert component.expected_points(request(1, minutes=90)) == 1
    assert component.expected_points(request(2, minutes=90)) == 2
    # 45 mins - use the short-appearance average
    assert component.expected_points(request(1, minutes=45)) == 0.5
    assert component.expected_points(request(2, minutes=45)) == 0.25
    # under 30 mins - zero
    assert component.expected_points(request(1, minutes=20)) == 0
    assert component.expected_points(request(1, minutes=0)) == 0
    # a player with no bonus history - use the average for their position
    assert component.expected_points(request(3, "MID", 90)) == 0.3
    assert component.expected_points(request(3, "FWD", 90)) == 0.4
    assert component.expected_points(request(3, "MID", 45)) == 0.1
    assert component.expected_points(request(3, "MID", 20)) == 0
    # no history for the player or their position
    assert component.expected_points(request(3, "DEF", 90)) == 0


def test_save_component():
    """Expected save points are the fitted average."""
    component = SaveComponent()
    component.fitted = FittedMeans(pd.Series({1: 1, 2: 2}), pd.Series({"GKP": 0.7}))

    # over 60 mins - return the fitted value
    assert component.expected_points(request(1, "GKP", 90)) == 1
    assert component.expected_points(request(2, "GKP", 90)) == 2
    # under 60 mins - zero
    assert component.expected_points(request(1, "GKP", 50)) == 0
    # a keeper with no history - use the average for goalkeepers
    assert component.expected_points(request(3, "GKP", 90)) == 0.7
    assert component.expected_points(request(3, "GKP", 50)) == 0
    # not a goalkeeper - zero
    assert component.expected_points(request(1, "DEF", 90)) == 0


def test_card_component():
    """Expected card points are the fitted average."""
    component = CardComponent()
    component.fitted = FittedMeans(
        pd.Series({1: -1, 2: -2}), pd.Series({"MID": -0.2, "DEF": -0.3})
    )

    # over 30 mins - return the fitted value
    assert component.expected_points(request(1, minutes=90)) == -1
    assert component.expected_points(request(2, minutes=45)) == -2
    # under 30 mins - zero
    assert component.expected_points(request(1, minutes=20)) == 0
    # a player with no card history - use the average for their position
    assert component.expected_points(request(3, "MID", 90)) == -0.2
    assert component.expected_points(request(3, "DEF", 90)) == -0.3
    assert component.expected_points(request(3, "DEF", 20)) == 0


def test_def_con_component():
    """Expected defensive contribution points, which goalkeepers never get."""
    component = DefConComponent()
    component.fitted = (
        FittedMeans(pd.Series({1: 1.5}), pd.Series({"DEF": 0.5})),
        FittedMeans(pd.Series({1: 0.1}), pd.Series({"DEF": 0.02})),
    )

    assert component.expected_points(request(1, "DEF", 90)) == 1.5
    assert component.expected_points(request(1, "DEF", 45)) == 0.1
    # a player with no history - use the average for their position
    assert component.expected_points(request(2, "DEF", 90)) == 0.5
    # a goalkeeper, whose position is not in the fitted data
    assert component.expected_points(request(3, "GKP", 90)) == 0


def test_unfitted_component_raises():
    """
    There is an error if a component is used before it has been fitted.

    Returning zero would look like a valid prediction.
    """
    for component in (
        BonusComponent(),
        CardComponent(),
        DefConComponent(),
        SaveComponent(),
    ):
        with pytest.raises(RuntimeError, match="not been fitted"):
            component.expected_points(request(1, "GKP", 90))
