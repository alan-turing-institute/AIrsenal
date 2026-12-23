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


class AvailabilityStatus(StrEnum):
    """
    What the FPL API says about whether a player will be available for a gameweek.

    A player's status can be different for each gameweek being predicted, as it depends
    on whether they are due back by then.
    """

    FIT = "fit"
    CHANCE_75 = "75%"
    CHANCE_50 = "50%"
    CHANCE_25 = "25%"
    # The rest are for players at 0%, but DUE_BACK_LATER includes those at 25% or 50%.
    NO_RETURN_DATE = "0%, no return date"
    # Due back by the gameweek being predicted, so either in it or before it.
    DUE_BACK_NOW = "0%, due back now"
    # due back after the gameweek being predicted
    DUE_BACK_LATER = "0%, due back later"
    # including on loan
    LEFT_CLUB = "0%, left club"


# The news isn't used for the others, as FPL's chance of playing already allows for it.
_STATUSES_USING_NEWS = (
    AvailabilityStatus.NO_RETURN_DATE,
    AvailabilityStatus.DUE_BACK_NOW,
)
# Words that don't say anything about the reason for an absence.
_STOP_WORDS = re.compile(
    r"\b(a|an|and|any|are|as|at|be|been|by|for|from|had|has|have|he|her|his|if|in|into|"
    r"is|it|its|no|not|of|off|on|onwards|or|out|she|that|the|their|them|they|this|to|"
    r"until|was|were|who|will|with)\b"
)


def get_status(
    chance: float | None, return_gameweek: float | None, news: str | None, gameweek: int
) -> AvailabilityStatus:
    """The status that applies when predicting `gameweek`."""
    if chance is None or chance == 100:
        return AvailabilityStatus.FIT
    if chance > 50:
        return AvailabilityStatus.CHANCE_75
    if return_gameweek is not None and return_gameweek > gameweek:
        return AvailabilityStatus.DUE_BACK_LATER
    if chance > 25:
        return AvailabilityStatus.CHANCE_50
    if chance > 0:
        return AvailabilityStatus.CHANCE_25
    if return_gameweek is not None and return_gameweek <= gameweek:
        return AvailabilityStatus.DUE_BACK_NOW
    if has_left_club(news or ""):
        return AvailabilityStatus.LEFT_CLUB
    return AvailabilityStatus.NO_RETURN_DATE


def _stated_chance(status: AvailabilityStatus, ahead: int) -> float:
    """
    What to assume about a status without any data: that the FPL API is right.

    This is relative to a player who is fit. The percentage is for the gameweek being
    predicted from, so a player at 0% has no chance of playing in it, even if they are
    due back.
    """
    if status == AvailabilityStatus.DUE_BACK_NOW:
        return 0.0 if ahead == 0 else 1.0
    return {
        AvailabilityStatus.FIT: 1.0,
        AvailabilityStatus.CHANCE_75: 0.75,
        AvailabilityStatus.CHANCE_50: 0.5,
        AvailabilityStatus.CHANCE_25: 0.25,
        AvailabilityStatus.NO_RETURN_DATE: 0.0,
        AvailabilityStatus.DUE_BACK_LATER: 0.0,
        AvailabilityStatus.LEFT_CLUB: 0.0,
    }[status]


def news_words(status: AvailabilityStatus, news: str | None) -> tuple[str, ...]:
    """
    The different words for why a player is out, if they are used for this status.

    Without the return date or chance of playing, as those are in the status.
    """
    if not news or status not in _STATUSES_USING_NEWS:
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
    shares: dict[AvailabilityStatus, tuple[float, ...]]
    # How much less players get after a longer absence. Zero is no difference.
    missed_exponents: dict[AvailabilityStatus, tuple[float, ...]]
    # what each word in the news adds to the log odds of the share
    word_effects: dict[str, float]

    def predict(
        self, status: AvailabilityStatus, ahead: int, n_missed: int, news: str | None
    ) -> float:
        """
        The share of their usual minutes.

        Args:
            n_missed: How many matches in a row they have just missed.
        """
        ahead = min(ahead, len(self.shares[status]) - 1)
        effect = sum(
            self.word_effects.get(word, 0.0) for word in news_words(status, news)
        )
        share = _change_odds(
            np.array(self.shares[status][ahead]), np.exp(np.array(effect))
        )
        return float(share * (1 + n_missed) ** -self.missed_exponents[status][ahead])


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
        examples: Past performances, with the "status", gameweeks "ahead", "n_missed",
            "news", "expected" minutes if fit, and "actual" minutes.
        prior_matches: The weight of the priors, in matches.
        word_prior_matches: The same for the effect of each word in the news.
    """
    aheads = range(n_gameweeks_ahead)
    weights = prior_matches, word_prior_matches
    fit = _fit(
        examples, {(AvailabilityStatus.FIT, ahead): 1.0 for ahead in aheads}, *weights
    )
    others = _fit(
        examples,
        {
            (status, ahead): _stated_chance(status, ahead)
            * fit.shares[AvailabilityStatus.FIT][ahead]
            for status in AvailabilityStatus
            if status != AvailabilityStatus.FIT
            for ahead in aheads
        },
        *weights,
    )
    return AvailabilityModel(
        shares=fit.shares | others.shares,
        missed_exponents=fit.missed_exponents | others.missed_exponents,
        word_effects=others.word_effects,
    )


def _fit(
    examples: pd.DataFrame,
    priors: dict[tuple[AvailabilityStatus, int], float],
    prior_matches: float,
    word_prior_matches: float,
) -> AvailabilityModel:
    """Fit the statuses and gameweeks ahead in `priors`, which has their shares."""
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

    def by_status(values: np.ndarray) -> dict[AvailabilityStatus, tuple[float, ...]]:
        return {
            status: tuple(
                float(value)
                for (other, _), value in zip(priors, values, strict=True)
                if other == status
            )
            for status, _ in priors
        }

    return AvailabilityModel(
        shares=by_status(share),
        missed_exponents=by_status(exponent),
        word_effects=dict(zip(vocabulary, effect.tolist(), strict=True)),
    )


def _group_examples(
    examples: pd.DataFrame, priors: dict[tuple[AvailabilityStatus, int], float]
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
            for key in zip(examples["status"], examples["ahead"], strict=True)
        ],
        product=examples["expected"] * examples["actual"] / FULL_MATCH**2,
        square=(examples["expected"] / FULL_MATCH) ** 2,
    )
    used = used[used["index"] >= 0]
    words = [
        news_words(status, news)
        for status, news in zip(used["status"], used["news"], strict=True)
    ]
    used = used.assign(words=pd.Series(words, index=used.index, dtype=object))
    return used.groupby(columns, as_index=False)[["product", "square"]].sum()
