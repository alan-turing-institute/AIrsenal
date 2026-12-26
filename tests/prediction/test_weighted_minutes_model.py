"""Tests for the weighted minutes model, with a made-up history and fit."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from airsenal.game.enums import Position
from airsenal.prediction.minutes_models import (
    WeightedMinutesModel,
    weighted,
)
from airsenal.prediction.minutes_models.availability import AvailabilityModel
from airsenal.prediction.minutes_models.history import MinutesFeatures
from airsenal.prediction.minutes_models.usual_minutes import (
    NewPlayerModel,
    weight_matches,
)
from airsenal.prediction.protocols import MinutesRequest

# The log odds of being available this gameweek, the next, and after that.
AVAILABILITY = AvailabilityModel(
    coefficients={
        f"{name}, {ahead} ahead": log_odds
        for name, values in {
            "fit": (4.0, 3.0, 2.0),
            "75%": (0.4, 0.8, 1.4),
            "50%": (-0.8, 0.0, 0.4),
            "25%": (-2.0, -1.4, -0.8),
            "0%, no return date": (-5.0, -3.0, -2.0),
            "0%, due back now": (-1.4, 0.4, 0.8),
        }.items()
        for ahead, log_odds in enumerate(values)
    }
    | {
        "fit, 0 ahead, log matches missed": -1.0,
        "75%, 0 ahead, log matches missed": -1.0,
        "news: suspended": 1.0,
        "news: knee": -1.0,
    },
    n_gameweeks_ahead=3,
)
NEW_PLAYERS = NewPlayerModel(
    band_minutes=np.array([0.0, 20.0, 80.0]),
    # only depends on how much more the player costs than the cheapest one
    coefficients=np.array([[0.0] * 4, [-2.0, 0.0, 1.0, 0.0], [-2.0, 0.0, 1.0, 0.0]]),
)


class _History:
    """What is known about one player, whichever gameweek it is."""

    def __init__(self):
        self.known = MinutesFeatures(
            gameweek=10,
            season="2526",
            position=Position.DEF,
            price=50,
            lowest_price=40,
            highest_team_price=70,
            chance=None,
            return_gameweek=None,
            news=None,
            this_season=np.full(10, 90.0),
            last_season=np.array([90.0]),
            n_missed=0,
            n_yellow_cards=0,
        )

    def is_in_fpl(self, player_id, season):  # noqa: ARG002
        return True

    def features(self, player_id, gameweek, season):  # noqa: ARG002
        return replace(self.known, gameweek=gameweek)

    def change(self, **changes):
        self.known = replace(
            self.known,
            **{
                k: np.array(v) if isinstance(v, list) else v for k, v in changes.items()
            },
        )


@pytest.fixture
def history():
    return _History()


@pytest.fixture(autouse=True)
def known(monkeypatch):
    """The probability of an absence known in advance."""
    known = {"probability": 0.0}
    monkeypatch.setattr(
        weighted, "known_absence_probability", lambda *_a, **_k: known["probability"]
    )
    return known


def _distribution(history, ahead=0, root_gameweek=10):
    model = WeightedMinutesModel()
    model.history = history
    model.availability = AVAILABILITY
    model.new_players = NEW_PLAYERS
    model.yellow_cards_per_minute = 0.1 / 90
    return model.predict(
        MinutesRequest(
            player=SimpleNamespace(player_id=1),
            root_gameweek=root_gameweek,
            fixture_gameweek=root_gameweek + ahead,
            season="2526",
            n_gameweeks=3,
            dbsession=None,
        )
    )


def _expected_minutes(history, ahead=0, root_gameweek=10):
    return _distribution(history, ahead, root_gameweek).expected_minutes


def test_recent_matches_count_more(history):
    history.change(this_season=[90.0, 0.0])
    returned = _expected_minutes(history)
    history.change(this_season=[0.0, 90.0])
    assert returned > _expected_minutes(history)


def test_last_season_matters_less_after_more_matches(history):
    history.change(last_season=[0.0], this_season=[90.0])
    after_one = _expected_minutes(history)
    history.change(this_season=[90.0] * 5)
    assert after_one < _expected_minutes(history)


@pytest.mark.parametrize("n_this_season", [0, 5, 19, 20, 30])
def test_window_is_filled_with_last_seasons_matches(history, n_this_season):
    """This season's matches are always used before any from last season."""
    history.change(this_season=[90.0] * n_this_season, last_season=[0.0] * 38)
    minutes, _ = weight_matches(
        history.known, n_matches=20, recency=0.85, last_season_weight=0.3
    )
    assert (minutes == 90).sum() == min(n_this_season, 20)
    assert len(minutes) == 20


def test_match_weights(history):
    history.change(this_season=[90.0, 80.0], last_season=[70.0, 60.0])
    minutes, weights = weight_matches(
        history.known, n_matches=3, recency=0.5, last_season_weight=0.1
    )
    assert minutes.tolist() == [90, 80, 70]
    assert weights.tolist() == pytest.approx([1, 0.5, 0.025])


def test_new_player_estimate_depends_on_price(history):
    history.change(this_season=[], last_season=[], price=40)
    cheap = _expected_minutes(history, root_gameweek=1)
    history.change(price=65)
    assert 0 < cheap < _expected_minutes(history, root_gameweek=1) < 90


def test_player_who_is_not_in_the_game(history, monkeypatch):
    monkeypatch.setattr(_History, "is_in_fpl", lambda *_: False)
    assert _expected_minutes(history) == 0


@pytest.mark.parametrize("ahead", [0, 1, 2, 5])
def test_lower_chance_of_playing_gives_fewer_minutes(history, ahead):
    minutes = []
    for chance in (0, 25, 50, 75, 100, None):
        history.change(chance=chance)
        minutes.append(_expected_minutes(history, ahead))
    assert minutes == sorted(minutes)
    assert len(set(minutes)) == 5
    assert minutes[-1] == minutes[-2]


@pytest.mark.parametrize("chance", [0, 25, 50])
def test_no_minutes_before_return_date(history, chance):
    history.change(chance=chance, return_gameweek=12)
    assert _expected_minutes(history, ahead=1) == 0
    assert _expected_minutes(history, ahead=2) > 0


@pytest.mark.parametrize("chance", [75, None])
def test_fewer_minutes_after_a_longer_absence(history, chance):
    minutes = []
    for n_missed in (1, 2, 5, 20):
        history.change(chance=chance, n_missed=n_missed)
        minutes.append(_expected_minutes(history))
    assert minutes == sorted(minutes, reverse=True)
    assert minutes[-1] > 0


def test_news_changes_the_chance_of_returning_when_due(history):
    history.change(chance=0, return_gameweek=11)
    minutes = []
    for reason in ("Knee injury", "Something new", "Suspended"):
        history.change(news=f"{reason} - Expected back 01 Jan")
        minutes.append(_expected_minutes(history, ahead=1))
    assert minutes == sorted(minutes)
    assert len(set(minutes)) == 3


def test_near_suspension(history):
    """A yellow card this gameweek means no minutes at all in the next one."""
    history.change(this_season=[90.0] * 20)
    fit = [_distribution(history, ahead) for ahead in range(3)]
    history.change(n_yellow_cards=4)
    risky = [_distribution(history, ahead) for ahead in range(3)]

    assert risky[0] == fit[0]
    booked = 0.1  # playing 90 minutes
    for ahead, chance in ((1, booked), (2, booked * (1 - booked))):
        assert risky[ahead].minutes == fit[ahead].minutes
        assert risky[ahead].probability_between(60, 91) == pytest.approx(
            (1 - chance) * fit[ahead].probability_between(60, 91)
        )


def test_suspension_is_less_likely_if_player_rarely_plays(history):
    def lost(minutes):
        history.change(this_season=minutes, n_yellow_cards=0)
        fit = _expected_minutes(history, ahead=1)
        history.change(n_yellow_cards=4)
        return 1 - _expected_minutes(history, ahead=1) / fit

    assert 0 < lost([90.0, 0.0] * 10) < lost([90.0] * 20)


def test_absence_known_in_advance(history, known):
    fit = _expected_minutes(history)
    known["probability"] = 0.5
    assert _expected_minutes(history) == pytest.approx(fit / 2)
    known["probability"] = 1.0
    assert _expected_minutes(history) == 0


def test_predicting_before_fitting_is_an_error():
    request = MinutesRequest(
        player=None,
        root_gameweek=10,
        fixture_gameweek=10,
        season="2526",
        n_gameweeks=1,
        dbsession=None,
    )
    with pytest.raises(RuntimeError, match="not been fitted"):
        WeightedMinutesModel().predict(request)
