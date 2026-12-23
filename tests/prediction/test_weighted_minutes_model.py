"""Tests for the weighted minutes model, with made-up matches and availability."""

import numpy as np
import pytest

from airsenal.game.enums import Position
from airsenal.prediction.minutes_models import WeightedMinutesModel, weighted
from airsenal.prediction.minutes_models.fitting import (
    FittedMinutes,
    Flag,
    NewPlayerModel,
)
from airsenal.prediction.protocols import MinutesRequest

FITTED = FittedMinutes(
    availability={
        Flag.FIT: (0.98, 0.95, 0.9),
        Flag.CHANCE_75: (0.6, 0.7, 0.8),
        Flag.CHANCE_50: (0.3, 0.5, 0.6),
        Flag.CHANCE_25: (0.1, 0.2, 0.3),
        Flag.OUT: (0.0, 0.05, 0.1),
        Flag.RETURNED: (0.2, 0.6, 0.7),
    },
    yellow_cards_per_minute=0.1 / 90,
    new_players=NewPlayerModel(
        minutes=(0.0, 20.0, 80.0),
        coefficients=np.array([[-2.0, 0.0, 1.0, 0.0], [-2.0, 0.0, 1.0, 0.0]]),
        lowest_price={("2526", Position.DEF): 40},
    ),
)


class _Player:
    player_id = 1

    def __init__(self, chance=None, return_gameweek=None, price=50):
        self._availability = (chance, return_gameweek)
        self._price = price

    def availability(self, gameweek, season):  # noqa: ARG002
        return self._availability

    def position(self, season):  # noqa: ARG002
        return Position.DEF

    def price(self, gameweek, season):  # noqa: ARG002
        return self._price


@pytest.fixture
def matches(monkeypatch):
    """The player's matches, yellow cards and known absences."""
    data = {"recent": [90.0] * 10, "previous": [90.0], "yellow_cards": 0, "known": 0.0}
    for name, key in {
        "get_recent_season_minutes": "recent",
        "get_previous_season_minutes": "previous",
        "count_yellow_cards": "yellow_cards",
        "known_absence_probability": "known",
    }.items():
        monkeypatch.setattr(weighted, name, lambda *_a, _key=key, **_k: data[_key])
    return data


def _distribution(player=None, ahead=0, root_gameweek=10):
    model = WeightedMinutesModel()
    model.fitted = FITTED
    return model.predict(
        MinutesRequest(
            player=player or _Player(),
            root_gameweek=root_gameweek,
            fixture_gameweek=root_gameweek + ahead,
            season="2526",
            n_gameweeks=3,
            dbsession=None,
        )
    )


def _expected_minutes(player=None, ahead=0, root_gameweek=10):
    return _distribution(player, ahead, root_gameweek).expected_minutes


def test_recent_matches_count_more(matches):
    matches["recent"] = [90.0, 0.0]
    dropped_out = [0.0, 90.0]
    returned = _expected_minutes()
    matches["recent"] = dropped_out
    assert returned > _expected_minutes()


def test_last_season_matters_less_after_more_matches(matches):
    matches["previous"] = [0.0]
    matches["recent"] = [90.0]
    after_one = _expected_minutes()
    matches["recent"] = [90.0] * 5
    assert after_one < _expected_minutes()


@pytest.mark.parametrize("n_recent", [0, 5, 19, 20, 30])
def test_window_is_filled_with_last_seasons_matches(matches, monkeypatch, n_recent):
    """This season's matches are always used before any from last season."""
    limits = []

    def previous(player, gameweek, season, n_matches_to_use, dbsession=None):
        limits.append(n_matches_to_use)
        return [0.0] * n_matches_to_use

    monkeypatch.setattr(weighted, "get_previous_season_minutes", previous)
    matches["recent"] = [90.0] * min(n_recent, 20)
    _expected_minutes()
    assert limits == ([20 - n_recent] if n_recent < 20 else [])


def test_new_player_estimate_depends_on_price(matches):
    matches["recent"] = matches["previous"] = []
    cheap = _expected_minutes(_Player(price=40), root_gameweek=1)
    expensive = _expected_minutes(_Player(price=65), root_gameweek=1)
    assert 0 < cheap < expensive < 90


@pytest.mark.parametrize("ahead", [0, 1, 2, 5])
def test_lower_chance_of_playing_gives_fewer_minutes(matches, ahead):
    minutes = [
        _expected_minutes(_Player(chance), ahead) for chance in (0, 25, 50, 75, 100)
    ]
    assert minutes == sorted(minutes)
    assert len(set(minutes)) == 5
    assert _expected_minutes(_Player(None), ahead) == minutes[-1]


@pytest.mark.parametrize("chance", [0, 25, 50])
def test_no_minutes_before_return_date(matches, chance):
    player = _Player(chance, return_gameweek=12)
    assert _expected_minutes(player, ahead=1) == 0
    assert _expected_minutes(player, ahead=2) > 0


def test_near_suspension(matches):
    """A yellow card this gameweek means no minutes at all in the next one."""
    matches["recent"] = [90.0] * 20
    fit = [_distribution(ahead=ahead) for ahead in range(3)]
    matches["yellow_cards"] = 4
    risky = [_distribution(ahead=ahead) for ahead in range(3)]

    assert risky[0] == fit[0]
    booked = 0.1  # playing 90 minutes
    for ahead, chance in ((1, booked), (2, booked * (1 - booked))):
        assert risky[ahead].minutes == fit[ahead].minutes
        assert risky[ahead].probability_between(60, 91) == pytest.approx(
            (1 - chance) * fit[ahead].probability_between(60, 91)
        )


def test_suspension_is_less_likely_if_player_rarely_plays(matches):
    def lost(recent):
        matches["recent"] = recent
        matches["yellow_cards"] = 0
        fit = _expected_minutes(ahead=1)
        matches["yellow_cards"] = 4
        return 1 - _expected_minutes(ahead=1) / fit

    assert 0 < lost([90.0, 0.0] * 10) < lost([90.0] * 20)


def test_absence_known_in_advance(matches):
    fit = _expected_minutes()
    matches["known"] = 0.5
    assert _expected_minutes() == pytest.approx(fit / 2)
    matches["known"] = 1.0
    assert _expected_minutes() == 0


def test_predicting_before_fitting_is_an_error(matches):
    request = MinutesRequest(
        player=_Player(),
        root_gameweek=10,
        fixture_gameweek=10,
        season="2526",
        n_gameweeks=1,
        dbsession=None,
    )
    with pytest.raises(RuntimeError, match="not been fitted"):
        WeightedMinutesModel().predict(request)
