"""Tests for fitting what injury flags and news mean, using made-up matches."""

import numpy as np
import pytest

from airsenal.game.enums import Position
from airsenal.prediction.minutes_models.availability import (
    AvailabilityStatus,
    PastMatch,
    fit_availability,
    get_status,
    news_words,
)
from airsenal.prediction.minutes_models.history import MinutesFeatures

N_AHEAD = 3


def _features(chance=None, return_gameweek=None, news=None, n_missed=0):
    return MinutesFeatures(
        gameweek=10,
        season="2526",
        position=Position.DEF,
        price=50,
        lowest_price=40,
        highest_team_price=70,
        chance=chance,
        return_gameweek=return_gameweek,
        news=news,
        this_season=np.array([]),
        last_season=np.array([]),
        n_missed=n_missed,
        n_yellow_cards=0,
    )


@pytest.mark.parametrize(
    ("chance", "return_gameweek", "expected"),
    [
        (None, None, AvailabilityStatus.FIT),
        (100, 8, AvailabilityStatus.FIT),
        (75, 12, AvailabilityStatus.CHANCE_75),
        (50, None, AvailabilityStatus.CHANCE_50),
        (25, 10, AvailabilityStatus.CHANCE_25),
        (25, 11, AvailabilityStatus.DUE_BACK_LATER),
        (0, None, AvailabilityStatus.NO_RETURN_DATE),
        (0, 9, AvailabilityStatus.DUE_BACK_NOW),
        (0, 10, AvailabilityStatus.DUE_BACK_NOW),
        (0, 11, AvailabilityStatus.DUE_BACK_LATER),
    ],
)
def test_get_status(chance, return_gameweek, expected):
    assert get_status(_features(chance, return_gameweek, "Knock"), 10) is expected


@pytest.mark.parametrize(
    ("chance", "news", "expected"),
    [
        (0, "Has joined Lyon permanently.", AvailabilityStatus.LEFT_CLUB),
        (None, "Has joined Lyon permanently.", AvailabilityStatus.FIT),
        (0, None, AvailabilityStatus.NO_RETURN_DATE),
    ],
)
def test_players_who_have_left_have_their_own_status(chance, news, expected):
    assert get_status(_features(chance, news=news), 10) is expected


@pytest.mark.parametrize(
    ("news", "words"),
    [
        ("Knee injury - Unknown return date", ["injury", "knee"]),
        ("Knee injury - Expected back 01 Jun", ["injury", "knee"]),
        ("Knock - 75% chance of playing", ["knock"]),
        ("Back injury - Expected back 14 Dec", ["back", "injury"]),
        ("Suspended until 05 Dec", ["suspended"]),
        ("Has joined Atlético on loan", ["atlético", "joined", "loan"]),
        ("", []),
        (None, []),
    ],
)
def test_words_in_news(news, words):
    assert news_words(news) == words


def _matches(features, share, ahead=1, n=50):
    """`n` matches where a player got a share of their usual 80 minutes."""
    return [PastMatch(features, 10 + ahead, 80.0, 80.0 * share)] * n


def _fit(*matches, penalty=0.001):
    return fit_availability(
        [match for group in matches for match in group],
        n_gameweeks_ahead=N_AHEAD,
        penalty=penalty,
    )


def _due_back(news=None):
    return _features(chance=0, return_gameweek=10, news=news)


@pytest.mark.parametrize("chance", [None, 75, 25])
def test_news_is_not_used_if_the_player_might_play(chance):
    model = _fit(
        _matches(_due_back("Suspended"), 0.9), _matches(_due_back("Knee injury"), 0.3)
    )
    assert model.predict(_features(chance, news="Knee injury"), 11) == model.predict(
        _features(chance), 11
    )


def test_fewer_minutes_after_a_longer_absence():
    model = _fit(
        _matches(_features(), 0.9, ahead=0),
        _matches(_features(n_missed=1), 0.7, ahead=0),
        _matches(_features(n_missed=5), 0.4, ahead=0),
    )
    shares = [model.predict(_features(n_missed=n), 10) for n in (0, 1, 3, 5, 10)]
    assert shares == sorted(shares, reverse=True)
    assert shares[0] == pytest.approx(0.9, abs=0.01)
    assert shares[1] == pytest.approx(0.7, abs=0.01)
    assert shares[3] == pytest.approx(0.4, abs=0.01)
    # there is nothing to suggest otherwise for the next gameweek
    assert model.predict(_features(n_missed=5), 11) == model.predict(_features(), 11)


def test_finds_words_of_players_who_return_when_due():
    model = _fit(
        _matches(_due_back("Suspended"), 0.9), _matches(_due_back("Knee injury"), 0.3)
    )
    assert model.predict(_due_back("Suspended"), 11) == pytest.approx(0.9, abs=0.02)
    assert model.predict(_due_back("Knee injury"), 11) == pytest.approx(0.3, abs=0.02)
    # both words were always together, so have the same effect
    assert model.coefficients["news: knee"] == pytest.approx(
        model.coefficients["news: injury"]
    )
    assert model.predict(_due_back("Alien abduction"), 11) == model.predict(
        _due_back(), 11
    )


def test_word_effects_shrink_with_few_matches():
    def effect(n):
        return _fit(
            _matches(_due_back("Injury"), 0.5, n=500),
            _matches(_due_back("Suspended"), 1.0, n=n),
            penalty=1.0,
        ).coefficients["news: suspended"]

    assert 0 < effect(1) < effect(10) < effect(100)


def test_later_gameweeks_use_the_last_one_fitted():
    features = _features(chance=50)
    model = _fit(_matches(features, 0.7, ahead=N_AHEAD - 1))
    last = model.predict(features, 10 + N_AHEAD - 1)
    assert last == pytest.approx(0.7, abs=0.01)
    assert model.predict(features, 20) == last


def test_availability_is_never_more_than_one():
    """Even if players got more than their usual minutes."""
    model = _fit(_matches(_features(), 1.5), _matches(_due_back("Back"), 1.5))
    for features in (_features(), _due_back("Back")):
        assert 0.95 < model.predict(features, 11) <= 1


def test_same_fit_whatever_order_the_matches_are_in():
    features = _features(chance=0, news="Knee", n_missed=2)
    knee = _matches(_features(chance=0, news="Knee"), 0.2)
    knock = _matches(_features(chance=0, news="Knock"), 0.4)
    assert _fit(knee, knock).predict(features, 11) == pytest.approx(
        _fit(knock, knee).predict(features, 11)
    )
