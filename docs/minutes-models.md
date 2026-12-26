# The weighted minutes model

How the default minutes model, `weighted`, works, and how it compares to the simpler
`recent` model (`--minutes-model recent`). The code is in
`airsenal/prediction/minutes_models`.

## How it works

The model predicts that a player will either repeat the minutes of one of their recent
matches, or not play at all:

1. **Usual minutes** (`usual_minutes.py`): what they might play if they are available,
   from their recent matches and their price.
2. **Availability** (`availability.py`): the share of those minutes we expect them to
   get, from their injury flag, the news and how many matches they have missed.
3. **Known absences and suspensions** (`weighted.py`): these reduce the availability.

For example, take a player with a 60% chance of 90 minutes and a 40% chance of 20 if
they are available. With an availability of 0.75, they have a 45% chance of 90 minutes,
30% of 20 minutes, and 25% of none.

Everything that can be measured is fitted to past matches each time the model is used.
`history.py` loads what was known before each gameweek, both to fit and to predict, so a
replay or backtest never uses the future. Only the settings in `WeightedMinutesConfig`
are chosen by hand.

### Usual minutes

These are from the last `n_matches` (20) matches that the player was available for, at
their current team. The latest has a weight of 1, and each one before that has 0.85
(`recency`) times the weight of the one after it. If there are too few matches this
season, last season's are used too, with their weights multiplied by 0.3
(`last_season_weight`).

If there are still fewer than 20, an estimate from the player's price is added, with the
weight of one more match. So it is all we use for a new player, and matters less with
each match they play. It is from a logistic regression for whether they play 0, 1-59,
60-79 or 80+ minutes, fitted to past players without any matches. It uses:

- their price, above the cheapest in their position
- how much cheaper they are than the most expensive player in the position at their team
- whether they joined after gameweek 1.

The second is needed because players at promoted teams are cheap even if they are first
choice.

### Availability

This is another logistic regression, fitted to the share of their usual minutes that
players got in past matches. It depends on:

- **Their status and the number of gameweeks ahead.** The status is from the FPL API's
  chance of playing, return date and news.
- **How many matches in a row they have missed.** Players just back from injury play less,
  particularly after a long absence. This applies until their first match back.
- **The words in the news**, for players with a 0% chance of playing. Common words like
  "the" are ignored, and so is the return date, as it is part of the status.

The coefficients are shrunk towards FPL's chance of playing, and towards nothing else
making a difference (`availability_penalty`). So with no data, a player at 75% is
predicted 75% of their usual minutes, and rare words have little effect. There is a
worked example in [the maths](#the-maths).

These are the fitted values before gameweek 17 of 2627. The first table is for players
who have not missed a match yet, without using the news:

| status | this gameweek | next | 2 ahead | 3 ahead |
|---|---|---|---|---|
| fit | 0.99 | 0.94 | 0.91 | 0.88 |
| 75% | 0.58 | 0.73 | 0.79 | 0.80 |
| 50% | 0.35 | 0.54 | 0.66 | 0.66 |
| 25% | 0.11 | 0.23 | 0.32 | 0.40 |
| 0%, no return date | 0.01 | 0.05 | 0.15 | 0.28 |
| 0%, due back by then | 0.02 | 0.78 | 0.77 | 0.81 |
| 0%, due back later (always 0) | 0 | 0 | 0 | 0 |
| 0%, left the club | 0.01 | 0.01 | 0.01 | 0.01 |

| matches missed in a row | 0 | 1 | 4 | 10 |
|---|---|---|---|---|
| fit, this gameweek | 0.99 | 0.82 | 0.56 | 0.35 |
| fit, next gameweek | 0.94 | 0.89 | 0.76 | 0.62 |
| 0%, due back by the next gameweek | 0.78 | 0.58 | 0.48 | 0.41 |

| news | this gameweek | next | 2 ahead | 3 ahead |
|---|---|---|---|---|
| Suspended, due back next gameweek | 0 | 0.93 | 0.93 | 0.94 |
| Concussion, due back next gameweek | 0 | 0.87 | 0.86 | 0.89 |
| Knee injury, due back next gameweek | 0 | 0.60 | 0.59 | 0.64 |
| Hamstring injury, no return date | 0.01 | 0.04 | 0.11 | 0.21 |
| Knee injury, no return date | 0.00 | 0.02 | 0.07 | 0.14 |

FPL's return dates are reliable for suspensions, but optimistic for injuries.

The database only has flags between 0% and 100% from 2526. The news and return dates
before then are not FPL's, but were worked out afterwards from Transfermarkt.

### Known absences and suspensions

- **Known absences** are players on loan facing their parent club, and those at
  international tournaments, from the `PlayerRisk` table. Both minutes models use these.
  FPL can be late to flag them: it only flagged players going to the Africa Cup of Nations
  in gameweek 17 of 2526, the first they missed. Loan restrictions are from the FPL API,
  which has been saved every day since gameweek 17 of 2627, or the packaged absences
  before that. We don't know if the API will give tournaments, so those are always from
  the packaged absences.
- **Suspensions** are for players one yellow card from a ban. The chance of missing a match
  is the chance of being booked in the one before: the average yellow cards per minute,
  times the player's expected minutes. This uses their yellow cards rather than
  `PlayerRisk`, so that it works in past seasons.

## The maths

Both parts of the model use logistic regression.

### Availability

Everything the availability depends on is a "term" with a value, and each term has a
coefficient. The sum of the values times the coefficients is the "log odds", which can be
any number. It is turned into a share between 0 and 1 by `1 / (1 + exp(-log odds))`:

| log odds | -5 | -3 | -1 | 0 | 1 | 3 | 5 |
|---|---|---|---|---|---|---|---|
| share | 0.01 | 0.05 | 0.27 | 0.50 | 0.73 | 0.95 | 0.99 |

For example, take a player with a knee injury, who has missed four matches and is due
back next gameweek. With the fit above, their terms for next gameweek are:

| term | value | coefficient | value × coefficient |
|---|---|---|---|
| `0%, due back now, 1 ahead` | 1 | 1.29 | 1.29 |
| `0%, due back now, 1 ahead, missed a match` | 1 | -0.96 | -0.96 |
| `0%, due back now, 1 ahead, log matches missed` | log(4) = 1.39 | -0.31 | -0.43 |
| `news: injury` | 1 | -0.16 | -0.16 |
| `news: knee` | 1 | -0.73 | -0.73 |

The log odds are the total, -0.98 (after rounding), so they are predicted 27% of their
usual minutes. With only the first term it would be 78%.

There are two terms for the matches missed, as missing one makes a big difference and
each one after that makes less. As log(1) is zero, "missed a match" is the effect of
missing one. The log is for any more: going from one to two matters as much as going from
five to ten.

**Fitting it.** `availability_loss` is how badly some coefficients explain past matches,
and `scipy.optimize.minimize` finds those with the lowest loss. For each match it is the
log loss, which is lowest if the predicted share is right:

    -share * log(predicted share) - (1 - share) * log(1 - predicted share)

As the predicted share depends on the log odds, this simplifies to the version in the
code, which also avoids taking the log of zero:

    log(1 + exp(log odds)) - share * log odds

The code also gives `minimize` the gradient, which is how much the loss changes with each
coefficient. For one match that is `(predicted share - share) * value`: how much too high
the prediction is, times the value of the term. `tests/prediction/test_minutes_losses.py`
checks this numerically.

- **Penalty.** `availability_penalty` times the squared distance of each coefficient from
  its starting value is added to the loss. So a coefficient only moves if enough matches
  support it.
- **Weights.** Each match is weighted by the player's usual minutes squared. Being wrong
  by a share of 0.1 is 9 minutes for a player who usually plays 90, but only 1 for one
  who usually plays 10.
- **Groups.** Most players are fit and haven't missed a match, so many matches have the
  same terms. The code fits to the average of each group, as it is faster and gives the
  same coefficients.

### New players

This has four outcomes, the bands of minutes, so each has its own coefficients. They give
a score for each band, and the scores are turned into probabilities that add up to one
("softmax"):

    probability = exp(score) / (sum of exp(score) for every band)

The loss for a match is minus the log of the probability of the band it was in. That is
zero if we were certain and right, and large if we thought it was very unlikely. The
gradient is like the one above: how much too high the probability of each band is, times
the value of the term. The penalty (`new_player_penalty`) is on the distance from zero,
where every band is equally likely.

Prices are used as logs. A difference of £0.5m matters more between the cheapest players
than between those who already cost £5m more than them.

## Results

Predictions for 21 three-gameweek windows in 2425, 2526 and 2627 (to gameweek 15), each
fitted only to earlier matches. Lower is better, except for accuracy.

| season | RMSE (minutes), recent | weighted | Brier score, recent | weighted | accuracy, recent | weighted |
|---|---|---|---|---|---|---|
| 2425 | 26.1 | 24.3 | 0.449 | 0.349 | 72.2% | 74.0% |
| 2526 | 26.3 | 24.0 | 0.417 | 0.322 | 74.2% | 76.0% |
| 2627 | 28.6 | 25.6 | 0.548 | 0.402 | 67.0% | 70.3% |

The Brier score and accuracy are for whether a player gets 0, 1-59, 60-79 or 80+ minutes.
Accuracy is how often the most likely group was right. For players that either model gives
at least 30 minutes, by what actually happened:

| minutes | performances | right, recent | right, weighted |
|---|---|---|---|
| 0 | 3171 | 30% | 31% |
| 1-59 | 3548 | 40% | 36% |
| 60-79 | 2324 | 20% | 16% |
| 80+ | 9368 | 71% | 80% |

Neither model is good at predicting who will be substituted, but the weighted model's
probabilities are right on average: it gives 60-79 minutes a 6.1% chance, and it happened
6.2% of the time.

Around 160-200 players a season have no Premier League matches for their team before
gameweek 1. `recent` always gives them zero minutes, and in the next three gameweeks they
got 29 on average. For those not flagged, the RMSE is 47.3 minutes with `recent` and 35.0
with `weighted`, which predicts 3 minutes too few on average.

### Settings

The pooled scores with one setting changed, from `tools/tune_minutes_model.py`. They make
little difference near the defaults, compared to the 2.3 minutes between the two models.

| setting | RMSE | Brier score |
|---|---|---|
| defaults | 24.453 | 0.3496 |
| `n_matches` 10 / 15 / 30 (default 20) | 24.596 / 24.489 / 24.435 | 0.3541 / 0.3506 / 0.3490 |
| `recency` 0.8 / 0.9 / 0.95 (0.85) | 24.435 / 24.543 / 24.733 | 0.3518 / 0.3487 / 0.3498 |
| `last_season_weight` 0.1 / 0.5 / 1 (0.3) | 24.484 / 24.465 / 24.541 | 0.3513 / 0.3490 / 0.3492 |
| `availability_penalty` 0.1 / 0.3 / 3 / 10 (1) | 24.471 / 24.460 / 24.457 / 24.477 | 0.3500 / 0.3498 / 0.3495 / 0.3496 |
| `new_player_penalty` 0.0005 / 0.01 (0.002) | 24.459 / 24.436 | 0.3496 / 0.3495 |

## What else was tried

These were no better, or not by enough to be worth the extra code:

- **Last season's average minutes**, instead of its matches. It is often an amount that the
  player never gets, e.g. 45 for one who plays half the matches.
- **News words for players at 25-75%.** Slightly worse.
- **Each player's own yellow card rate.** Worse, even when shrunk towards the average.
- **Other inputs for new players**: whether they are a goalkeeper, whether their team was
  promoted, their price rank at their team, and their minutes for another Premier League
  team.
- **Minimising the squared error in minutes directly**, with a separate formula for the
  matches missed. The logistic regression is as accurate and much simpler.

One idea is worth another look: how many managers own a new player. It reduced their RMSE
in gameweek 1 by 1-5 minutes. But the database only has ownership at the deadline for past
gameweeks, so we don't know how much it would help when predicting days earlier.
