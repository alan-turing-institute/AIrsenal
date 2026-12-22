"""Tests for scoring a squad, and its settings."""

import pytest

from airsenal.optimization.squad_score import (
    DEFAULT_DISCOUNT,
    SquadScoringConfig,
    get_discount_factor,
)
from airsenal.squad.squad import SubWeights


def test_sub_weights_defaults():
    assert SubWeights().GKP == 0.03
    assert SubWeights().outfield == (0.65, 0.3, 0.1)


def test_sub_weights_none():
    assert SubWeights.none().GKP == 0.0
    assert SubWeights.none().outfield == (0.0, 0.0, 0.0)


def test_sub_weights_for_bench_boost():
    """The weights used by `Squad.total_points_for_subs` for a bench boost."""
    assert SubWeights.full().GKP == 1.0
    assert SubWeights.full().outfield == (1.0, 1.0, 1.0)


def test_sub_weights_are_immutable():
    with pytest.raises(AttributeError):
        SubWeights().GKP = 0.5


def test_squad_scoring_config_defaults():
    config = SquadScoringConfig()
    assert config.sub_weights == SubWeights()
    assert config.dummy_sub_cost == 45
    assert config.budget == 1000


def test_squad_scoring_configs_do_not_share_sub_weights():
    """Changing one config's weights must not change any others."""
    assert SquadScoringConfig().sub_weights is not SquadScoringConfig().sub_weights


def test_discount_factor():
    assert get_discount_factor(1, 1) == 1
    assert get_discount_factor(1, 2) == DEFAULT_DISCOUNT
    assert get_discount_factor(1, 4) == DEFAULT_DISCOUNT**3
