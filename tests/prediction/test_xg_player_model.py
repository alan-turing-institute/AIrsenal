"""
Tests for the player model fitted to expected goals.

It predicts each player's share of their team's expected goals, so chances count whether
or not they are scored. `tests/e2e/test_player_models.py` tests it with a database.
"""

import numpy as np
import pytest

from airsenal.game.enums import Position
from airsenal.prediction.player_models import build_player_model
from airsenal.prediction.player_models.xg import (
    DEFAULT_XG_GOAL_WEIGHT,
    DEFAULT_XG_N_GOALS_PRIOR,
    DEFAULT_XG_PLAYER_EPSILON,
    XGPlayerConfig,
    XGPlayerModel,
)

# No prior, time weighting, calibration or actual goals, so that the shares can be
# calculated directly from the expected goals.
NO_TIME_WEIGHTING = XGPlayerConfig(
    epsilon=None, n_goals_prior=0, calibrate=False, goal_weight=0.0
)


def fit_data(
    *,
    expected_goals,
    expected_assists,
    team_expected_goals,
    goals=None,
    assists=None,
    minutes=None,
    position="MID",
    drop_expected=(),
):
    """
    Training data for a player model, with `n_players` and `n_matches`.

    By default `goals` and `assists` are the expected values rounded down.
    """
    expected_goals = np.asarray(expected_goals, dtype=float)
    expected_assists = np.asarray(expected_assists, dtype=float)
    team_expected_goals = np.asarray(team_expected_goals, dtype=float)
    n_players, n_matches = expected_goals.shape
    goals = np.floor(expected_goals) if goals is None else np.asarray(goals)
    assists = np.floor(expected_assists) if assists is None else np.asarray(assists)
    team_goals = np.floor(team_expected_goals)
    y = np.stack([goals, assists, team_goals - goals - assists], axis=2)
    data = {
        "position": position,
        "player_ids": np.arange(n_players),
        "nplayer": n_players,
        "nmatch": n_matches,
        "minutes": 90 * np.ones((n_players, n_matches))
        if minutes is None
        else np.asarray(minutes),
        "y": y,
        "alpha": np.ones(3),
        "time_diff": np.zeros((n_players, n_matches)),
        "expected_goals": expected_goals,
        "expected_assists": expected_assists,
        "team_expected_goals": team_expected_goals,
    }
    for key in drop_expected:
        del data[key]
    return data


def shares(model):
    """(prob_score, prob_assist) for each player."""
    involvement = model.predict_involvement()
    return involvement.prob_score, involvement.prob_assist


def test_a_share_is_of_the_teams_expected_goals():
    """
    One of the two players has a quarter of their team's expected goals.

    There is no prior or scaling, so this should be their share.
    """
    data = fit_data(
        expected_goals=np.full((2, 4), 0.5),
        expected_assists=np.zeros((2, 4)),
        team_expected_goals=np.full((2, 4), 2.0),
    )
    prob_score, _ = shares(XGPlayerModel(NO_TIME_WEIGHTING).fit(data))
    assert prob_score == pytest.approx([0.25, 0.25])


def test_a_goalless_match_is_still_evidence():
    """
    Matches where the team doesn't score are still used by the model.

    Both players have the same expected goals, but one's team scored in all four matches
    and the other's in none. They should have the same share, whereas a model fitted to
    goals would have no data for the second player.
    """
    data = fit_data(
        expected_goals=np.full((2, 4), 0.5),
        expected_assists=np.zeros((2, 4)),
        team_expected_goals=np.full((2, 4), 2.0),
        # the second player's team never scored
        goals=np.array([[1.0] * 4, [0.0] * 4]),
        assists=np.zeros((2, 4)),
    )
    data["y"][1] = 0
    prob_score, _ = shares(XGPlayerModel(NO_TIME_WEIGHTING).fit(data))
    assert prob_score[0] == pytest.approx(prob_score[1])


def test_a_bigger_share_of_the_same_chances_rates_higher():
    data = fit_data(
        expected_goals=np.array([[0.8] * 4, [0.4] * 4, [0.1] * 4]),
        expected_assists=np.zeros((3, 4)),
        team_expected_goals=np.full((3, 4), 1.6),
    )
    prob_score, _ = shares(XGPlayerModel().fit(data))
    assert list(prob_score) == sorted(prob_score, reverse=True)


def test_a_player_who_played_half_the_match_is_rated_per_ninety():
    """
    A player's share is for a full match.

    So it is twice as high for a player with the same expected goals in half the
    minutes. This uses `scale_goals_by_minutes`, like the model fitted to goals.
    """
    data = fit_data(
        expected_goals=np.full((2, 4), 0.4),
        expected_assists=np.zeros((2, 4)),
        team_expected_goals=np.full((2, 4), 2.0),
        minutes=np.array([[90.0] * 4, [45.0] * 4]),
    )
    prob_score, _ = shares(XGPlayerModel(NO_TIME_WEIGHTING).fit(data))
    assert prob_score[1] == pytest.approx(2 * prob_score[0])


def test_calibration_is_what_the_window_converted_its_chances_into():
    """
    Players get more FPL assists than their expected assists, so we adjust for this.

    Here the players have 12 assists from 6 expected assists, so the fitted share should
    be doubled.
    """
    data = fit_data(
        expected_goals=np.zeros((2, 4)),
        expected_assists=np.full((2, 4), 0.75),
        team_expected_goals=np.full((2, 4), 3.0),
        goals=np.zeros((2, 4)),
        assists=np.full((2, 4), 1.5),
    )
    model = XGPlayerModel(XGPlayerConfig(epsilon=None, n_goals_prior=0)).fit(data)
    assert model.creation == pytest.approx(2.0)
    _, prob_assist = shares(model)
    assert prob_assist == pytest.approx([0.5, 0.5])


def test_calibration_can_be_turned_off():
    data = fit_data(
        expected_goals=np.zeros((2, 4)),
        expected_assists=np.full((2, 4), 0.75),
        team_expected_goals=np.full((2, 4), 3.0),
        goals=np.zeros((2, 4)),
        assists=np.full((2, 4), 1.5),
    )
    model = XGPlayerModel(NO_TIME_WEIGHTING).fit(data)
    assert model.creation == 1.0
    _, prob_assist = shares(model)
    assert prob_assist == pytest.approx([0.25, 0.25])


def test_a_position_that_neither_scores_nor_is_expected_to_is_not_a_division_by_zero():
    """For example, goalkeepers may not have any expected goals."""
    data = fit_data(
        expected_goals=np.zeros((2, 4)),
        expected_assists=np.zeros((2, 4)),
        team_expected_goals=np.full((2, 4), 2.0),
    )
    model = XGPlayerModel().fit(data)
    assert (model.finishing, model.creation) == (1.0, 1.0)
    prob_score, prob_assist = shares(model)
    assert prob_score == pytest.approx([0.0, 0.0])
    assert prob_assist == pytest.approx([0.0, 0.0])


def test_blending_all_the_way_to_goals_is_fitting_to_goals():
    """
    With a mixing weight of one, only goals are used and not expected goals.

    This should be the same as the conjugate model.
    """
    data = fit_data(
        expected_goals=np.full((2, 4), 0.5),
        expected_assists=np.zeros((2, 4)),
        team_expected_goals=np.full((2, 4), 2.0),
        goals=np.array([[2.0] * 4, [0.0] * 4]),
        assists=np.zeros((2, 4)),
    )
    config = XGPlayerConfig(epsilon=None, n_goals_prior=0, goal_weight=1.0)
    prob_score, _ = shares(XGPlayerModel(config).fit(data))
    assert prob_score == pytest.approx([1.0, 0.0])


def test_the_prior_is_the_one_for_the_position_being_fitted():
    """
    Each position can have a different prior, using the position in the training data.

    Two positions have the same data here, but only one has a prior. It should pull the
    shares towards the average, and the shares without a prior should not change.
    """
    config = XGPlayerConfig(
        epsilon=None,
        calibrate=False,
        goal_weight=0.0,
        n_goals_prior={"MID": 0, "FWD": 400},
    )
    counts = {
        "expected_goals": np.array([[1.2] * 4, [0.1] * 4]),
        "expected_assists": np.zeros((2, 4)),
        "team_expected_goals": np.full((2, 4), 2.0),
    }
    light = shares(XGPlayerModel(config).fit(fit_data(position="MID", **counts)))[0]
    heavy = shares(XGPlayerModel(config).fit(fit_data(position="FWD", **counts)))[0]
    assert light[0] > heavy[0]
    assert light[1] < heavy[1]


def test_a_single_prior_is_still_a_single_prior():
    """The same prior can be used for every position, as in the tuning tools."""
    config = XGPlayerConfig(n_goals_prior=12)
    assert config.prior_for("MID") == 12
    assert config.prior_for(None) == 12


def test_a_per_position_prior_needs_the_data_to_say_which_position():
    """
    There is an error if the training data has no position.

    The default config has a prior for each position, so we need to know which to use.
    """
    data = fit_data(
        expected_goals=np.full((2, 4), 0.5),
        expected_assists=np.zeros((2, 4)),
        team_expected_goals=np.full((2, 4), 2.0),
    )
    del data["position"]
    with pytest.raises(ValueError, match="which position"):
        XGPlayerModel().fit(data)


def test_a_position_the_prior_has_never_heard_of_is_refused():
    data = fit_data(
        expected_goals=np.full((2, 4), 0.5),
        expected_assists=np.zeros((2, 4)),
        team_expected_goals=np.full((2, 4), 2.0),
        position="MNG",
    )
    with pytest.raises(ValueError, match="No n_goals_prior for position 'MNG'"):
        XGPlayerModel().fit(data)


def test_a_mixing_weight_outside_zero_and_one_is_refused():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        XGPlayerConfig(goal_weight=1.5)


def test_time_weighting_prefers_the_recent_chances():
    """Recent matches matter more than ones from two years ago."""
    data = fit_data(
        expected_goals=np.array([[1.0, 0.0], [0.0, 1.0]]),
        expected_assists=np.zeros((2, 2)),
        team_expected_goals=np.full((2, 2), 2.0),
    )
    # the first match is the older one
    data["time_diff"] = np.array([[2.0, 0.0], [2.0, 0.0]])
    prob_score, _ = shares(
        XGPlayerModel(XGPlayerConfig(n_goals_prior=0, calibrate=False)).fit(data)
    )
    assert prob_score[1] > prob_score[0]


@pytest.mark.parametrize(
    "dropped", ["expected_goals", "expected_assists", "team_expected_goals"]
)
def test_training_data_without_expected_goals_is_refused(dropped):
    """There is an error, rather than fitting to goals instead."""
    data = fit_data(
        expected_goals=np.full((2, 4), 0.5),
        expected_assists=np.zeros((2, 4)),
        team_expected_goals=np.full((2, 4), 2.0),
        drop_expected=[dropped],
    )
    with pytest.raises(ValueError, match=dropped):
        XGPlayerModel().fit(data)


def test_training_data_where_nothing_was_recorded_is_refused():
    """
    The error should suggest a different model to use.

    There are no expected goals before season 2223, so this model can't be used for
    earlier seasons.
    """
    data = fit_data(
        expected_goals=np.full((2, 4), np.nan),
        expected_assists=np.full((2, 4), np.nan),
        team_expected_goals=np.full((2, 4), np.nan),
    )
    with pytest.raises(ValueError, match=r"No match") as excinfo:
        XGPlayerModel().fit(data)
    assert "2223" in str(excinfo.value)
    assert "conjugate" in str(excinfo.value)


def test_matches_with_no_expected_goals_are_dropped_not_zeroed():
    """Matches with missing data are different to matches without any chances."""
    recorded = fit_data(
        expected_goals=np.full((2, 4), 0.5),
        expected_assists=np.zeros((2, 4)),
        team_expected_goals=np.full((2, 4), 2.0),
    )
    partial = fit_data(
        expected_goals=np.full((2, 4), 0.5),
        expected_assists=np.zeros((2, 4)),
        team_expected_goals=np.full((2, 4), 2.0),
    )
    partial["expected_goals"][:, 0] = np.nan
    assert shares(XGPlayerModel().fit(partial))[0] == pytest.approx(
        shares(XGPlayerModel().fit(recorded))[0]
    )


def test_an_unfitted_model_says_so():
    with pytest.raises(RuntimeError, match="not been fitted"):
        XGPlayerModel().predict_involvement()


def test_the_table_entry_builds_the_default_configuration():
    model = build_player_model("xg")
    assert isinstance(model, XGPlayerModel)
    assert model.config == XGPlayerConfig()
    assert model.config.epsilon == DEFAULT_XG_PLAYER_EPSILON
    assert model.config.goal_weight == DEFAULT_XG_GOAL_WEIGHT
    assert set(DEFAULT_XG_N_GOALS_PRIOR) == {str(p) for p in Position}
