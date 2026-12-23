# The weighted minutes model

How the default minutes model, `weighted`, works, and how it compares to the simpler
`recent` model (`--minutes-model recent`). Anything that can be measured from past matches is fitted each
time it is used. Only the settings in `WeightedMinutesConfig` are chosen by hand, using
`tools/tune_minutes_model.py`.

## Results

Predictions for 21 three-gameweek windows in 2425, 2526 and 2627 (to gameweek 15), each
fitted only to earlier matches. Lower is better, except for accuracy.

| season | RMSE (minutes), recent | weighted | Brier score, recent | weighted | accuracy, recent | weighted |
|---|---|---|---|---|---|---|
| 2425 | 26.1 | 24.3 | 0.449 | 0.349 | 72.2% | 74.1% |
| 2526 | 26.3 | 24.0 | 0.417 | 0.322 | 74.2% | 76.0% |
| 2627 | 28.6 | 25.6 | 0.548 | 0.401 | 67.0% | 70.3% |

The Brier score and accuracy are for whether a player gets 0, 1-59, 60-79 or 80+ minutes.
Accuracy is how often the most likely group was right. For players that either model gives
at least 30 minutes, by what actually happened:

| minutes | performances | right, recent | right, weighted |
|---|---|---|---|
| 0 | 3192 | 30% | 31% |
| 1-59 | 3554 | 40% | 36% |
| 60-79 | 2328 | 20% | 16% |
| 80+ | 9389 | 71% | 80% |

Neither model is good at predicting who will be substituted. The weighted model's
probabilities are right on average: it gives 60-79 minutes a 6.1% chance, and it happened
6.2% of the time.

## Settings

The pooled scores with one setting changed. All of them make little difference near the
defaults, compared to a difference of 2.3 minutes between the two models.

| setting | RMSE | Brier score |
|---|---|---|
| defaults | 24.442 | 0.3492 |
| `n_matches` 10 / 15 / 30 (default 20) | 24.588 / 24.479 / 24.424 | 0.3538 / 0.3503 / 0.3486 |
| `recency` 0.8 / 0.9 / 0.95 (0.85) | 24.426 / 24.530 / 24.717 | 0.3515 / 0.3482 / 0.3492 |
| `last_season_weight` 0.1 / 0.5 / 1 (0.3) | 24.471 / 24.455 / 24.532 | 0.3509 / 0.3486 / 0.3488 |
| `availability_prior_matches` 1 / 3 / 30 (10) | 24.445 / 24.443 / 24.445 | 0.3493 / 0.3493 / 0.3491 |
| `word_prior_matches` 0.3 / 3 / 10 (1) | 24.444 / 24.445 / 24.450 | 0.3492 / 0.3492 / 0.3493 |
| `new_player_penalty` 0.0005 / 0.01 (0.002) | 24.453 / 24.441 | 0.3492 / 0.3495 |

Last season's matches are used individually. Their average is worse, as it is often an
amount of minutes the player never gets, e.g. 45 for one who plays half the matches.

## What is fitted

`fit` loads what was known before the gameweek being predicted
(`prediction/minutes_models/history.py`), so a replay or backtest never uses the future.
The same history is used to fit the model (`fitting.py` and `availability.py`) and to
predict (`weighted.py`).

**Availability.** The model works out what it would have predicted for every past
performance if the player was fit, and compares it to the minutes they got. This gives a
multiplier for each status (from FPL's chance of playing, return date and news) and
number of gameweeks ahead. Fitted before gameweek 17 of 2627:

| status | this gameweek | next | 2 ahead | 3 ahead |
|---|---|---|---|---|
| fit | 0.99 | 0.95 | 0.91 | 0.89 |
| 75% | 0.57 | 0.72 | 0.79 | 0.79 |
| 50% | 0.32 | 0.53 | 0.67 | 0.69 |
| 25% | 0.08 | 0.26 | 0.40 | 0.50 |
| 0%, no return date | 0.01 | 0.12 | 0.25 | 0.37 |
| 0%, due back by then | 0.11 | 0.75 | 0.77 | 0.81 |
| 0%, due back later | 0 | 0 | 0 | 0 |
| 0%, left the club | 0.00 | 0.00 | 0.00 | 0.00 |

These are for players who have not missed any matches yet, and before using the news.

`recent` treats 75% as fit, and 50% or less as out until any return date, then fit.

The FPL API's flags between 0% and 100% are only in the database from 2526. Before there
is data, each status is assumed to mean what it says, e.g. 75% of the minutes of a fit
player. Players due back later are always assumed to miss the gameweek. `availability_prior_matches` sets how quickly the data takes over.

**After an absence.** Players just back from injury play less in their first match, and less
again if they were out for longer. The availability is multiplied by
`(1 + matches missed) ** -exponent`, with an exponent fitted for each status and number
of gameweeks ahead. For players who are fit now, or who were due back by then:

| matches missed in a row | 0 | 1 | 4 | 10 |
|---|---|---|---|---|
| fit, this gameweek | 1.00 | 0.79 | 0.57 | 0.43 |
| fit, next gameweek | 1.00 | 0.91 | 0.80 | 0.71 |
| 0%, due back by the next gameweek | 1.00 | 0.85 | 0.69 | 0.57 |

It only applies until their first match back. In the second they got 94% of their usual
minutes, and from the third there was no difference. The RMSE for players still out or not
yet back fell from 19.0 to 17.9, and from 14.3 to 12.4 for those who had missed at least
four matches.

**Injury news.** For players at 0%, each word in the news changes the odds of the
availability, whether or not there is a return date. The effects are shrunk towards none,
so words that are rare don't matter much. Return dates and stop words are ignored. The
availability from the same fit:

| news | this gameweek | next | 2 ahead | 3 ahead |
|---|---|---|---|---|
| Suspended, due back next gameweek | - | 0.89 | 0.90 | 0.92 |
| Concussion, due back next gameweek | - | 0.82 | 0.83 | 0.86 |
| Knee injury, due back next gameweek | - | 0.48 | 0.50 | 0.56 |
| Hamstring injury, no return date | 0.01 | 0.06 | 0.14 | 0.23 |
| Knee injury, no return date | 0.00 | 0.04 | 0.09 | 0.15 |

FPL's return dates are reliable for suspensions, but optimistic for injuries: those
players got 39% of their usual minutes in the gameweek they were due back. In 2526 and
2627, using the news reduced the RMSE for players due back from 30.5 to 29.2, and for those
with no return date from 5.8 to 5.5. It made no real difference in 2425, where the news and
return dates are not FPL's but were worked out afterwards from Transfermarkt.

Players whose news says they have left the club, including on loan, have a status of
their own instead. "Transferred to" doesn't count: it is Transfermarkt's wording, for time at
another club before joining this one.

Words are not used for players with a 25-75% chance of playing. They made the predictions
slightly worse, even with effects fitted only to those players.

**Yellow cards.** The rate per minute played, over all players.

**Players with no matches to go on.** About 160-200 players a season have no Premier League
matches for their team before gameweek 1, and `recent` predicts them zero minutes. They
play about 27-33 minutes on average. A multinomial logistic regression predicts whether
they will play 0, 1-59, 60-79 or 80+ minutes, from:

- their price, above the cheapest in the position
- how much cheaper they are than the most expensive player in the position at their team
- whether they are a goalkeeper, and whether they joined after gameweek 1.

Without the second, players at promoted teams are predicted too few minutes, as they are
cheap even if they are first choice. With it, whether a team is promoted makes no
difference. The minutes RMSE and bias for new players at gameweek 1, over the next three
gameweeks:

| | `recent` | without price gap | with price gap |
|---|---|---|---|
| all new players | 45.1 (-26.3) | 37.3 (-8.9) | 33.2 (-0.9) |
| at promoted teams | 47.2 (-28.1) | 40.3 (-12.7) | 34.2 (-2.6) |

The model isn't too keen on new players: the best squads for gameweek 1 of 2425, 2526 and
2627 have none of them.

These were tried too, and not used:

- The ratio of the price to the most expensive at their team was worse than the difference.
- Price rank in the position at their team was as good as the price difference, but needs
  an assumption about how many of each position play.
- Minutes last season for another Premier League team made little difference.
- How many managers own them. This is worth another look: it reduced the RMSE for new
  players in gameweek 1 by 1-5 minutes, depending on the season. But the database has
  ownership at the deadline for past gameweeks, so we don't know how much it would help
  when predicting days earlier.

In the first season in the database we don't know who is new, so it is only used if there
isn't a later one. In that case the model is fitted to everyone in gameweek 1.

## Absences known in advance

`PlayerRisk` has two kinds, which are treated differently:

- **Certain absences**: players on loan facing their parent club, and international
  tournaments. Both minutes models use these. FPL only flagged players going to the
  Africa Cup of Nations in gameweek 17 of 2526, so in gameweek 16 they were predicted
  about 50 minutes in each of the next two gameweeks. They played about one and none.
  The FPL API gives loan restrictions, which have been saved every day since gameweek 17
  of 2627. Gameweeks before that use the packaged absences in past seasons. We don't know
  if the API will give tournaments, so those are always from the absences.
- **Suspension risks**: players one yellow card from a suspension. This is worked out from
  their yellow cards rather than `PlayerRisk`, so it also works in past seasons. In
  gameweek 17 of 2627 the two agreed for all but one player.

A player who gets that yellow card misses the next match entirely (102 of 104 regular
starters did), so the weighted model gives it a chance of zero minutes, and doesn't change
the minutes they get otherwise. The chance is that of being booked in the gameweek before:
the fitted yellow card rate, times the minutes they are expected to play. Using each
player's own rate was worse, even when shrunk towards the average.
