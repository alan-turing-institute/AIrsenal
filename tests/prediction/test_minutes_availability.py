"""Tests for fitting what injury flags and news mean, using made-up examples."""

import numpy as np
import pandas as pd
import pytest

from airsenal.prediction.minutes_models.availability import (
    Flag,
    fit_availability,
    get_flag,
    news_words,
)

N_AHEAD = 3


@pytest.mark.parametrize(
    ("chance", "return_gameweek", "expected"),
    [
        (None, None, Flag.FIT),
        (100, 8, Flag.FIT),
        (75, 12, Flag.CHANCE_75),
        (50, None, Flag.CHANCE_50),
        (25, 10, Flag.CHANCE_25),
        (25, 11, None),
        (0, None, Flag.OUT),
        (0, 10, Flag.RETURNED),
        (0, 11, None),
    ],
)
def test_get_flag(chance, return_gameweek, expected):
    assert get_flag(chance, return_gameweek, "Knock", gameweek=10) is expected


def test_players_who_have_left_have_their_own_flag():
    news = "Has joined Lyon permanently."
    assert get_flag(0, None, news, gameweek=10) is Flag.LEFT
    assert get_flag(None, None, news, gameweek=10) is Flag.FIT
    assert get_flag(0, None, None, gameweek=10) is Flag.OUT


def _examples(flag, share, ahead=1, n_missed=0, news=None, n=50):
    return pd.DataFrame(
        {
            "flag": [flag] * n,
            "ahead": ahead,
            "n_missed": n_missed,
            "news": news,
            "expected": 80.0,
            "actual": 80.0 * share,
        }
    )


def _fit(*examples, word_prior_matches=0.01):
    return fit_availability(
        pd.concat(examples, ignore_index=True),
        n_gameweeks_ahead=N_AHEAD,
        prior_matches=0.01,
        word_prior_matches=word_prior_matches,
    )


@pytest.mark.parametrize(
    ("news", "words"),
    [
        ("Knee injury - Unknown return date", ("injury", "knee")),
        ("Knee injury - Expected back 01 Jun", ("injury", "knee")),
        ("Knock - 75% chance of playing", ("knock",)),
        ("Back injury - Expected back 14 Dec", ("back", "injury")),
        ("Suspended until 05 Dec", ("suspended",)),
        ("Has joined Atlético on loan", ("atlético", "joined", "loan")),
        ("", ()),
        (None, ()),
    ],
)
def test_words_in_news(news, words):
    assert news_words(Flag.OUT, news) == words


@pytest.mark.parametrize("flag", [Flag.FIT, Flag.CHANCE_75, Flag.CHANCE_25])
def test_news_is_not_used_if_the_player_might_play(flag):
    assert news_words(flag, "Knee injury - 75% chance of playing") == ()


def test_finds_share_after_each_length_of_absence():
    model = _fit(
        *(
            _examples(Flag.FIT, 0.9 * (1 + n) ** -0.5, ahead=0, n_missed=n)
            for n in (0, 1, 5)
        )
    )
    assert model.shares[Flag.FIT][0] == pytest.approx(0.9, abs=0.01)
    assert model.missed_exponents[Flag.FIT][0] == pytest.approx(0.5, abs=0.01)
    assert model.predict(Flag.FIT, 0, 3, None) == pytest.approx(0.45, abs=0.01)
    # there is nothing to suggest otherwise for the next gameweek
    assert model.predict(Flag.FIT, 1, 3, None) == pytest.approx(1.0, abs=0.01)


def test_finds_words_of_players_who_return_when_due():
    model = _fit(
        _examples(Flag.RETURNED, 0.9, news="Suspended"),
        _examples(Flag.RETURNED, 0.3, news="Knee injury"),
    )
    assert model.predict(Flag.RETURNED, 1, 0, "Suspended") == pytest.approx(
        0.9, abs=0.02
    )
    assert model.predict(Flag.RETURNED, 1, 0, "Knee injury") == pytest.approx(
        0.3, abs=0.02
    )
    # both words were always together, so have the same effect
    assert model.word_effects["knee"] == pytest.approx(model.word_effects["injury"])
    unknown = model.predict(Flag.RETURNED, 1, 0, "Alien abduction")
    assert unknown == model.predict(Flag.RETURNED, 1, 0, None)


def test_word_effects_shrink_with_few_examples():
    def effect(n):
        return _fit(
            _examples(Flag.RETURNED, 0.5, news="Injury", n=500),
            _examples(Flag.RETURNED, 1.0, news="Suspended", n=n),
            word_prior_matches=1.0,
        ).word_effects["suspended"]

    assert 0 < effect(1) < effect(10) < effect(100)


def test_later_gameweeks_use_the_last_one_fitted():
    model = _fit(_examples(Flag.CHANCE_50, 0.7, ahead=N_AHEAD - 1))
    assert model.predict(Flag.CHANCE_50, 10, 0, None) == model.predict(
        Flag.CHANCE_50, N_AHEAD - 1, 0, None
    )
    assert model.predict(Flag.CHANCE_50, 10, 0, None) == pytest.approx(0.7, abs=0.01)


def test_shares_are_never_more_than_one():
    model = _fit(_examples(Flag.FIT, 1.5), _examples(Flag.RETURNED, 1.5, news="Back"))
    for flag in Flag:
        for ahead in range(N_AHEAD):
            assert 0 <= model.predict(flag, ahead, 0, "Back") <= 1


def test_same_fit_whatever_order_the_examples_are_in():
    examples = pd.concat(
        [_examples(Flag.OUT, 0.2, news="Knee"), _examples(Flag.OUT, 0.4, news="Knock")]
    )
    shuffled = examples.sample(frac=1, random_state=np.random.default_rng(1))
    assert _fit(examples).predict(Flag.OUT, 1, 2, "Knee") == pytest.approx(
        _fit(shuffled).predict(Flag.OUT, 1, 2, "Knee")
    )
