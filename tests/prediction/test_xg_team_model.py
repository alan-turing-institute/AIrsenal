"""
Tests for the team model fitted to expected goals.

It fits attack and defence ratings together, to account for the strength of the teams
each team has played. `tests/e2e/test_team_models.py` tests it with a database.
"""

import numpy as np
import pytest

from airsenal.prediction.team_models import build_team_model
from airsenal.prediction.team_models.scorelines import (
    DEFAULT_GOAL_DISPERSION,
    ConwayMaxwellScorelines,
)
from airsenal.prediction.team_models.xg import (
    DEFAULT_XG_EPSILON,
    XGTeamConfig,
    XGTeamModel,
)

TEAMS = ["AAA", "BBB", "CCC", "DDD"]


def training_data(matches, *, with_expected_goals=True):
    """Training data from a list of (home, away, home xG, away xG) tuples."""
    home, away, home_xg, away_xg = zip(*matches, strict=True)
    data = {
        "home_team": np.array(home),
        "away_team": np.array(away),
        "home_goals": np.round(home_xg).astype(int),
        "away_goals": np.round(away_xg).astype(int),
        "time_diff": np.zeros(len(matches)),
        "neutral_venue": np.zeros(len(matches)),
        "game_weights": np.ones(len(matches)),
    }
    if with_expected_goals:
        data["home_expected_goals"] = np.array(home_xg, dtype=float)
        data["away_expected_goals"] = np.array(away_xg, dtype=float)
    return data


def round_robin(strength):
    """Every team plays the others home and away, with `strength[team]` xG each time."""
    return [
        (home, away, strength[home] * 1.2, strength[away])
        for home in strength
        for away in strength
        if home != away
    ]


def test_the_ratings_average_one():
    """
    The ratings are relative to the league average.

    Without this, teams' ratings could not be compared between two fitted models.
    """
    model = XGTeamModel().fit(
        training_data(round_robin({t: 1.0 + i for i, t in enumerate(TEAMS)}))
    )
    assert np.mean(list(model.attack.values())) == pytest.approx(1.0)
    assert np.mean(list(model.defence.values())) == pytest.approx(1.0)


def test_a_team_that_creates_more_has_a_better_attack():
    strength = {"AAA": 3.0, "BBB": 2.0, "CCC": 1.0, "DDD": 0.5}
    model = XGTeamModel().fit(training_data(round_robin(strength)))
    ratings = [model.attack[team] for team in strength]
    assert ratings == sorted(ratings, reverse=True)


def test_home_advantage_is_the_league_average_not_a_team_rating():
    """Every team has a higher xG at home here, so their ratings should be equal."""
    model = XGTeamModel().fit(training_data(round_robin(dict.fromkeys(TEAMS, 1.5))))
    assert model.home_mean > model.away_mean
    assert model.predict_expected_goals("AAA", "BBB", home=True) > (
        model.predict_expected_goals("AAA", "BBB", home=False)
    )


def test_an_easy_schedule_is_not_a_good_attack():
    """
    A team's attack rating depends on the defences they have played against.

    AAA and BBB both have 2.0 xG per match, but AAA plays CCC (who usually concede 1.2)
    and BBB plays DDD (who usually concede 2.5). So AAA should have a better attack
    rating, even though their average xG is the same.
    """
    matches = [
        *[("AAA", "CCC", 2.0, 0.5) for _ in range(6)],
        *[("CCC", "AAA", 3.0, 2.0) for _ in range(6)],
        *[("BBB", "DDD", 2.0, 0.5) for _ in range(6)],
        *[("DDD", "BBB", 0.3, 2.0) for _ in range(6)],
        # CCC and DDD play each other too, so their defences are comparable
        *[("CCC", "DDD", 3.0, 0.5) for _ in range(6)],
        *[("DDD", "CCC", 0.3, 3.0) for _ in range(6)],
    ]
    model = XGTeamModel().fit(training_data(matches))
    assert model.attack["AAA"] > model.attack["BBB"]
    # opponents' xG is multiplied by the defence rating, so higher is worse
    assert model.defence["DDD"] > model.defence["CCC"]


def test_a_prediction_is_the_venue_the_attack_and_the_defence():
    model = XGTeamModel().fit(training_data(round_robin(dict.fromkeys(TEAMS, 1.5))))
    expected = model.home_mean * model.attack["AAA"] * model.defence["BBB"]
    assert model.predict_expected_goals("AAA", "BBB") == pytest.approx(expected)


def test_a_new_team_is_the_league_average_until_it_plays():
    model = XGTeamModel().fit(training_data(round_robin(dict.fromkeys(TEAMS, 1.5))))
    model.add_new_team("NEW")
    assert "NEW" in model.teams
    assert model.attack["NEW"] == 1.0
    assert model.predict_expected_goals("NEW", "AAA") == pytest.approx(
        model.home_mean * model.defence["AAA"]
    )


def test_shrinkage_pulls_a_short_record_towards_the_average():
    """One very good match should not make a team the best in the league."""
    matches = [
        ("AAA", "BBB", 6.0, 0.1),
        *[("CCC", "DDD", 1.5, 1.5) for _ in range(20)],
        *[("DDD", "CCC", 1.5, 1.5) for _ in range(20)],
    ]
    heavy = XGTeamModel(XGTeamConfig(prior_matches=20.0)).fit(training_data(matches))
    light = XGTeamModel(XGTeamConfig(prior_matches=0.5)).fit(training_data(matches))
    assert light.attack["AAA"] > heavy.attack["AAA"]


def test_training_data_without_expected_goals_is_refused():
    """There is an error, rather than fitting to goals instead."""
    with pytest.raises(ValueError, match="expected goals"):
        XGTeamModel().fit(
            training_data(
                round_robin(dict.fromkeys(TEAMS, 1.5)), with_expected_goals=False
            )
        )


def test_training_data_where_nothing_was_recorded_is_refused():
    """
    The error should suggest a different model to use.

    There are no expected goals before season 2223, so this model can't be used for
    earlier seasons, although it is the default.
    """
    data = training_data(round_robin(dict.fromkeys(TEAMS, 1.5)))
    data["home_expected_goals"] = np.full(len(data["home_team"]), np.nan)
    with pytest.raises(ValueError, match=r"No match") as excinfo:
        XGTeamModel().fit(data)
    assert "2223" in str(excinfo.value)
    assert "extended" in str(excinfo.value)


def test_matches_with_no_expected_goals_are_dropped_not_zeroed():
    """Matches with missing data are different to matches without any chances."""
    matches = round_robin(dict.fromkeys(TEAMS, 1.5))
    data = training_data(matches)
    data["home_expected_goals"][0] = np.nan
    model = XGTeamModel().fit(data)
    assert model.home_mean == pytest.approx(1.8)


def test_an_unfitted_model_says_so():
    with pytest.raises(RuntimeError, match="not been fitted"):
        XGTeamModel().predict_expected_goals("AAA", "BBB")


def test_a_team_nobody_has_heard_of_is_predicted_as_a_promoted_one():
    """This is the same as for teams added with `add_new_team`."""
    model = XGTeamModel(XGTeamConfig(promoted_like_bottom=2)).fit(
        training_data(round_robin({t: 1.0 + i for i, t in enumerate(TEAMS)}))
    )
    assert model.predict_expected_goals("NEVER_SEEN", "AAA") == pytest.approx(
        model.home_mean * model.promoted_attack * model.defence["AAA"]
    )


def test_by_default_a_team_with_no_record_is_an_average_one():
    """
    Teams without any data, such as promoted teams, have average ratings by default.

    There is an option to assume they are similar to the relegated teams instead, which
    is more realistic but gave worse predictions in the two seasons we could test. See
    docs/xg-models.md.
    """
    model = XGTeamModel().fit(
        training_data(round_robin({t: 1.0 + i for i, t in enumerate(TEAMS)}))
    )
    assert model.config.promoted_like_bottom is None
    assert model.promoted_attack == 1.0
    assert model.promoted_defence == 1.0
    model.add_new_team("NEW")
    assert model.attack["NEW"] == 1.0


def test_the_table_entry_wraps_it_so_it_has_scorelines():
    """
    It predicts expected goals, but we need the probability of each scoreline.

    We use a Conway-Maxwell distribution rather than a Poisson, so that its spread can
    be tuned. See `DEFAULT_GOAL_DISPERSION`.
    """
    built = build_team_model("xg")
    assert isinstance(built, ConwayMaxwellScorelines)
    assert built.dispersion == DEFAULT_GOAL_DISPERSION
    assert isinstance(built.model, XGTeamModel)


def test_the_table_entry_passes_epsilon_to_the_model():
    """`--epsilon` sets the time weighting, which this model uses."""
    assert build_team_model("xg").model.config.epsilon == DEFAULT_XG_EPSILON
    assert build_team_model("xg", 0.25).model.config.epsilon == 0.25


def test_time_weighting_prefers_what_happened_recently():
    """
    If a team gets worse, its rating should be mostly based on recent matches.

    AAA had the best attack in the league a year ago but is average now, and the other
    teams haven't changed. Without time weighting, AAA's rating is the average of both
    periods.

    Every team must play both home and away, as otherwise the change in AAA's attack
    could be fitted as a change in home advantage.
    """
    steady = {"BBB": 1.5, "CCC": 1.5, "DDD": 1.5}
    old_matches = round_robin({"AAA": 3.0, **steady})
    new_matches = round_robin({"AAA": 0.5, **steady})
    data = training_data([*old_matches, *new_matches])
    data["time_diff"] = np.array([1.0] * len(old_matches) + [0.0] * len(new_matches))

    flat = XGTeamModel(XGTeamConfig(epsilon=0.0)).fit(data)
    weighted = XGTeamModel(XGTeamConfig(epsilon=2.0)).fit(data)
    assert weighted.attack["AAA"] < flat.attack["AAA"]
    # the average rating is always one, so the other teams' ratings go up
    for team in steady:
        assert weighted.attack[team] > flat.attack[team]


def test_a_promoted_team_is_rated_like_the_teams_it_replaced():
    """
    Promoted teams can be given similar ratings to the worst teams in the league.

    Teams without any matches in the training data are assumed to be promoted.
    """
    strength = {"AAA": 3.0, "BBB": 2.0, "CCC": 1.0, "DDD": 0.5}
    model = XGTeamModel(XGTeamConfig(promoted_like_bottom=2)).fit(
        training_data(round_robin(strength))
    )
    model.add_new_team("NEW")
    assert model.attack["NEW"] < 1.0
    assert model.attack["NEW"] == pytest.approx(
        (model.attack["CCC"] + model.attack["DDD"]) / 2
    )
    # it should have a lower xG than an average team
    assert (
        model.predict_expected_goals("NEW", "AAA")
        < model.home_mean * model.defence["AAA"]
    )


def test_the_ratings_do_not_depend_on_how_far_ahead_the_target_is():
    """
    `time_diff` is the time from each match to the gameweek being predicted.

    So predicting further ahead reduces the weight of every match, which would make the
    prior stronger and move the ratings towards the league average. The weights are
    rescaled to avoid this, so fitting to the same matches for a gameweek one season
    later should give the same ratings.
    """
    strength = {"AAA": 3.0, "BBB": 2.0, "CCC": 1.0, "DDD": 0.5}
    matches = round_robin(strength)
    near = training_data(matches)
    near["time_diff"] = np.linspace(0.0, 1.0, len(matches))
    far = training_data(matches)
    far["time_diff"] = near["time_diff"] + 1.0

    fitted_near = XGTeamModel().fit(near)
    fitted_far = XGTeamModel().fit(far)
    for team in strength:
        assert fitted_far.attack[team] == pytest.approx(fitted_near.attack[team])
        assert fitted_far.defence[team] == pytest.approx(fitted_near.defence[team])


def test_the_weights_sum_to_the_number_of_matches():
    """
    So `prior_matches` is always equivalent to that number of matches.

    Otherwise increasing epsilon would reduce the total weight, making the prior
    stronger, and the two could not be tuned separately. The bpl models and
    `scale_goals_by_minutes` do the same.
    """
    matches = round_robin(dict.fromkeys(TEAMS, 1.5))
    data = training_data(matches)
    data["time_diff"] = np.linspace(2.0, 3.0, len(matches))
    played = np.ones(len(matches), dtype=bool)
    for epsilon in (0.0, 0.3, 0.6, 2.0):
        weights = XGTeamModel(XGTeamConfig(epsilon=epsilon))._weights(data, played)
        assert weights.sum() == pytest.approx(len(matches))
    # older matches should still have less weight
    weights = XGTeamModel()._weights(data, played)
    assert weights.min() < weights.max()


def test_the_fit_stops_when_the_ratings_stop_moving():
    """
    The fit runs until it converges, rather than for a fixed number of iterations.

    It converges faster if most teams have played each other, so the number of
    iterations needed depends on the fixtures.
    """
    matches = round_robin({"AAA": 2.4, "BBB": 1.6, "CCC": 1.2, "DDD": 0.7})
    settled = XGTeamModel().fit(training_data(matches))
    plenty = XGTeamModel(XGTeamConfig(max_iterations=1000)).fit(training_data(matches))
    for team in TEAMS:
        assert settled.attack[team] == pytest.approx(plenty.attack[team], abs=1e-12)
        assert settled.defence[team] == pytest.approx(plenty.defence[team], abs=1e-12)


def test_a_badly_connected_schedule_still_reaches_its_fixed_point():
    """
    The fit is slower to converge if AAA only plays CCC, and BBB only plays DDD.

    The ratings are still wrong by 1e-3 after ten iterations, which would be enough for
    real fixtures. The default maximum should be high enough for both.
    """
    matches = [
        *[("AAA", "CCC", 2.0, 0.5) for _ in range(6)],
        *[("CCC", "AAA", 3.0, 2.0) for _ in range(6)],
        *[("BBB", "DDD", 2.0, 0.5) for _ in range(6)],
        *[("DDD", "BBB", 0.3, 2.0) for _ in range(6)],
        *[("CCC", "DDD", 3.0, 0.5) for _ in range(6)],
        *[("DDD", "CCC", 0.3, 3.0) for _ in range(6)],
    ]
    short = XGTeamModel(XGTeamConfig(max_iterations=10)).fit(training_data(matches))
    full = XGTeamModel().fit(training_data(matches))
    plenty = XGTeamModel(XGTeamConfig(max_iterations=1000)).fit(training_data(matches))
    assert abs(short.attack["AAA"] - plenty.attack["AAA"]) > 1e-5
    assert full.attack["AAA"] == pytest.approx(plenty.attack["AAA"], abs=1e-12)


def test_a_cap_of_one_pass_is_honoured():
    """The fit stops at the maximum number of iterations, even if not converged."""
    matches = round_robin({"AAA": 2.4, "BBB": 1.6, "CCC": 1.2, "DDD": 0.7})
    once = XGTeamModel(XGTeamConfig(max_iterations=1)).fit(training_data(matches))
    settled = XGTeamModel().fit(training_data(matches))
    assert once.attack["AAA"] != pytest.approx(settled.attack["AAA"], abs=1e-9)
