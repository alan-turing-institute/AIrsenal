"""
Tests for fitting the bonus, save and card points.

These use each player's average points, shrunk towards the average for all players.
`test_points.py` tests the predicted points calculated from them.
"""

import pandas as pd

from airsenal.prediction.point_components import (
    fit_bonus_points,
    fit_card_points,
    fit_save_points,
    mean_group_prior,
)
from airsenal.prediction.point_components.empirical_bayes import FittedMeans
from tests.conftest import past_data_session_scope


def test_mean_group_prior():
    """The empirical Bayes mean, including the prior."""
    df = pd.DataFrame(
        {
            "player_id": [1, 1, 1, 1, 2, 2],
            "bonus": [1, 1, 1, 1, 2, 2],
            "season": ["2526"] * 6,
            "gameweek": [1] * 6,
            "position": ["MID"] * 4 + ["FWD"] * 2,
        }
    )

    mean_1 = mean_group_prior(df, "player_id", "bonus", n_prior=0)
    assert mean_1.loc[1] == 1
    assert mean_1.loc[2] == 2

    n_prior = 6
    prior = 8 / 6
    mean_1_exp = (1 * 4 + n_prior * prior) / (4 + n_prior)
    mean_2_exp = (2 * 2 + n_prior * prior) / (2 + n_prior)
    mean_actual = mean_group_prior(df, "player_id", "bonus", n_prior=n_prior)
    assert mean_actual.loc[1] == mean_1_exp
    assert mean_actual.loc[2] == mean_2_exp

    mean_pos = mean_group_prior(
        df, "player_id", "bonus", n_prior=n_prior, prior_by_position=True
    )
    assert mean_pos.loc[1] == 1
    assert mean_pos.loc[2] == 2


def test_fit_bonus():
    with past_data_session_scope() as ts:
        df_bonus = fit_bonus_points(gameweek=1, season="1819", dbsession=ts)
        assert len(df_bonus) == 2
        for df in df_bonus:
            assert isinstance(df, FittedMeans)
            for means in (df.players, df.positions):
                assert len(means) > 0
                assert all(means <= 3)
                assert all(means >= 0)


def test_fit_saves():
    with past_data_session_scope() as ts:
        df_saves = fit_save_points(gameweek=1, season="1819", dbsession=ts)
        assert isinstance(df_saves, FittedMeans)
        assert len(df_saves.players) > 0
        assert all(df_saves.players >= 0)
        # only fitted to goalkeepers
        assert list(df_saves.positions.index) == ["GKP"]


def test_fit_cards():
    with past_data_session_scope() as ts:
        df_cards = fit_card_points(gameweek=1, season="1819", dbsession=ts)
        assert isinstance(df_cards, FittedMeans)
        for means in (df_cards.players, df_cards.positions):
            assert len(means) > 0
            assert all(means <= 0)
            assert all(means >= -3)
