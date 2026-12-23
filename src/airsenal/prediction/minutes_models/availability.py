"""What injury flags and news mean for a player's minutes, fitted to past matches."""

import re
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from airsenal.game.player_news import get_reason, has_left_club

FULL_MATCH = 90.0
# A longer absence can't matter more than this. It is far above any fitted value.
_MAX_MISSED_EXPONENT = 2.0


class Flag(StrEnum):
    """What the FPL API says about whether a player will be available."""

    FIT = "fit"
    CHANCE_75 = "75%"
    CHANCE_50 = "50%"
    CHANCE_25 = "25%"
    # with no date given for their return
    OUT = "0%"
    # 0%, but due back by the gameweek being predicted
    RETURNED = "0%, due back"
    # 0%, as they are now at another club
    LEFT = "left club"


# The news isn't used for the others, as FPL's chance of playing already allows for it.
_FLAGS_USING_NEWS = (Flag.OUT, Flag.RETURNED)
# Words that don't say anything about the reason for an absence.
_STOP_WORDS = re.compile(
    r"\b(a|an|and|any|are|as|at|be|been|by|for|from|had|has|have|he|her|his|if|in|into|"
    r"is|it|its|no|not|of|off|on|onwards|or|out|she|that|the|their|them|they|this|to|"
    r"until|was|were|who|will|with)\b"
)


def get_flag(
    chance: float | None, return_gameweek: float | None, news: str | None, gameweek: int
) -> Flag | None:
    """
    The flag that applies when predicting `gameweek`.

    None if the player is not due back by then, so is certain to miss it.
    """
    if chance is None or chance == 100:
        return Flag.FIT
    if chance > 50:
        return Flag.CHANCE_75
    if return_gameweek is not None and return_gameweek > gameweek:
        return None
    if chance > 25:
        return Flag.CHANCE_50
    if chance > 0:
        return Flag.CHANCE_25
    if return_gameweek is not None:
        return Flag.RETURNED
    return Flag.LEFT if has_left_club(news or "") else Flag.OUT


def _stated_chance(flag: Flag, ahead: int) -> float:
    """
    What to assume about a flag without any data: that the FPL API is right.

    This is relative to a player with no flag. The percentage is for the gameweek being
    predicted from, so a player at 0% has no chance of playing in it, even if they are
    due back.
    """
    if flag == Flag.RETURNED:
        return 0.0 if ahead == 0 else 1.0
    return {
        Flag.FIT: 1.0,
        Flag.CHANCE_75: 0.75,
        Flag.CHANCE_50: 0.5,
        Flag.CHANCE_25: 0.25,
        Flag.OUT: 0.0,
        Flag.LEFT: 0.0,
    }[flag]


def news_words(flag: Flag, news: str | None) -> tuple[str, ...]:
    """
    The different words for why a player is out, if they are used for this flag.

    Without the return date or chance of playing, as those are in the flag.
    """
    if not news or flag not in _FLAGS_USING_NEWS:
        return ()
    reason = _STOP_WORDS.sub("", get_reason(news).lower())
    return tuple(sorted(set(re.findall(r"[^\W\d_]{2,}", reason))))


@dataclass(frozen=True)
class AvailabilityModel:
    """
    Predicts a player's minutes, as a share of what they would get if fit.

    `shares` and `missed_exponents` have a value for each gameweek ahead of the one
    being predicted from, starting with that gameweek. The last is used for later ones.
    """

    # for a player who has not missed a match yet, before allowing for the news
    shares: dict[Flag, tuple[float, ...]]
    # How much less players get after a longer absence. Zero is no difference.
    missed_exponents: dict[Flag, tuple[float, ...]]
    # what each word in the news adds to the log odds of the share
    word_effects: dict[str, float]

    def predict(self, flag: Flag, ahead: int, n_missed: int, news: str | None) -> float:
        """
        The share of their usual minutes.

        Args:
            n_missed: How many matches in a row they have just missed.
        """
        ahead = min(ahead, len(self.shares[flag]) - 1)
        effect = sum(
            self.word_effects.get(word, 0.0) for word in news_words(flag, news)
        )
        share = _change_odds(
            np.array(self.shares[flag][ahead]), np.exp(np.array(effect))
        )
        return float(share * (1 + n_missed) ** -self.missed_exponents[flag][ahead])


def _change_odds(share: np.ndarray, ratio: np.ndarray) -> np.ndarray:
    """Multiply the odds of a share. This leaves 0 and 1 as they are."""
    return share * ratio / (1 - share + share * ratio)


def fit_availability(
    examples: pd.DataFrame,
    n_gameweeks_ahead: int,
    prior_matches: float,
    word_prior_matches: float,
) -> AvailabilityModel:
    """
    Fit the availability with the lowest squared error in minutes.

    The priors are FPL's stated chance of playing, and that neither the length of an
    absence nor the news make a difference.

    Args:
        examples: Past performances, with the "flag", gameweeks "ahead", "n_missed",
            "news", "expected" minutes if fit, and "actual" minutes.
        prior_matches: The weight of the priors, in matches.
        word_prior_matches: The same for the effect of each word in the news.
    """
    aheads = range(n_gameweeks_ahead)
    weights = prior_matches, word_prior_matches
    no_flag = _fit(examples, {(Flag.FIT, ahead): 1.0 for ahead in aheads}, *weights)
    flagged = _fit(
        examples,
        {
            (flag, ahead): _stated_chance(flag, ahead) * no_flag.shares[Flag.FIT][ahead]
            for flag in Flag
            if flag != Flag.FIT
            for ahead in aheads
        },
        *weights,
    )
    return AvailabilityModel(
        shares=no_flag.shares | flagged.shares,
        missed_exponents=no_flag.missed_exponents | flagged.missed_exponents,
        word_effects=flagged.word_effects,
    )


def _fit(
    examples: pd.DataFrame,
    priors: dict[tuple[Flag, int], float],
    prior_matches: float,
    word_prior_matches: float,
) -> AvailabilityModel:
    """Fit the flags and gameweeks ahead in `priors`, which has their shares."""
    prior = np.array(list(priors.values()))
    n_shares = len(prior)
    groups = _group_examples(examples, priors)
    index = groups["index"].to_numpy(dtype=int)
    log_missed = np.log1p(groups["n_missed"].to_numpy(dtype=float))
    product, square = groups["product"].to_numpy(), groups["square"].to_numpy()
    vocabulary = sorted({word for words in groups["words"] for word in words})
    has_word = np.array(
        [[word in words for word in vocabulary] for words in groups["words"]],
        dtype=float,
    ).reshape(len(groups), len(vocabulary))

    def loss(values: np.ndarray) -> tuple[float, np.ndarray]:
        """The squared error, without the part that is the same for every fit."""
        share, exponent, effect = np.split(values, [n_shares, 2 * n_shares])
        ratio = np.exp(has_word @ effect)
        scale = 1 - share[index] + share[index] * ratio
        decay = np.exp(-exponent[index] * log_missed)
        predicted = _change_odds(share[index], ratio) * decay
        error = 2 * (square * predicted - product)
        by_share = error * decay * ratio / scale**2
        by_exponent = -error * predicted * log_missed
        by_effect = error * predicted * (1 - share[index]) / scale
        gradient = [
            np.bincount(index, by_share, n_shares)
            + 2 * prior_matches * (share - prior),
            np.bincount(index, by_exponent, n_shares) + 2 * prior_matches * exponent,
            has_word.T @ by_effect + 2 * word_prior_matches * effect,
        ]
        return (
            float(
                (square * predicted**2 - 2 * product * predicted).sum()
                + prior_matches * (((share - prior) ** 2).sum() + (exponent**2).sum())
                + word_prior_matches * (effect**2).sum()
            ),
            np.concatenate(gradient),
        )

    n_words = len(vocabulary)
    fitted = minimize(
        loss,
        np.concatenate([prior, np.zeros(n_shares + n_words)]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0, 1)] * n_shares
        + [(0, _MAX_MISSED_EXPONENT)] * n_shares
        + [(None, None)] * n_words,
    )
    share, exponent, effect = np.split(fitted.x, [n_shares, 2 * n_shares])

    def by_flag(values: np.ndarray) -> dict[Flag, tuple[float, ...]]:
        return {
            flag: tuple(
                float(value)
                for (other, _), value in zip(priors, values, strict=True)
                if other == flag
            )
            for flag, _ in priors
        }

    return AvailabilityModel(
        shares=by_flag(share),
        missed_exponents=by_flag(exponent),
        word_effects=dict(zip(vocabulary, effect.tolist(), strict=True)),
    )


def _group_examples(
    examples: pd.DataFrame, priors: dict[tuple[Flag, int], float]
) -> pd.DataFrame:
    """
    The sums needed for the squared error of examples with the same prediction.

    These are of the expected minutes times the actual minutes, and of the expected
    minutes squared, in full matches.
    """
    columns = ["index", "n_missed", "words"]
    if examples.empty:
        return pd.DataFrame(columns=[*columns, "product", "square"], dtype=float)
    positions = {key: i for i, key in enumerate(priors)}
    used = examples.assign(
        index=[
            positions.get(key, -1)
            for key in zip(examples["flag"], examples["ahead"], strict=True)
        ],
        product=examples["expected"] * examples["actual"] / FULL_MATCH**2,
        square=(examples["expected"] / FULL_MATCH) ** 2,
    )
    used = used[used["index"] >= 0]
    words = [
        news_words(flag, news)
        for flag, news in zip(used["flag"], used["news"], strict=True)
    ]
    used = used.assign(words=pd.Series(words, index=used.index, dtype=object))
    return used.groupby(columns, as_index=False)[["product", "square"]].sum()
