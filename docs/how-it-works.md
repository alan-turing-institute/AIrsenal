# How AIrsenal works

What's in the database, and how a points prediction is calculated. For installation
and the commands to run, see the [README](../README.md). For where the code lives,
see [architecture.md](architecture.md), and for how to add your own model, see
[adding-a-model.md](adding-a-model.md).

## Database

The database holds data from the previous three FPL seasons (packaged in the repo at
`src/airsenal/data`) and the current season (from the FPL API), plus the user's own squad
and AIrsenal's predictions and suggestions. Much of the historical data was compiled with
the help of [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League).

The schema is defined with `sqlalchemy` in `airsenal.db.models`.

**Football club data**

- **Team** — short and full name, and FPL ID, for each team in each season.
- **Fixture** — every past and future scheduled fixture: home team, away team, date,
  gameweek, season.
- **Result** — home and away goals for each fixture that has been played.
- **FifaTeamRating** — FIFA (the game) team ratings from https://www.fifaindex.com/teams/,
  used mainly to estimate the strength of promoted teams.

**Player data**

- **Player** — name and ID for every player who has been in the game in the last three
  seasons. For players active in the current season the ID matches the FPL player ID,
  and the FPL API also gives their `birth_date` and `region` (their nationality, e.g.
  "England").
- **PlayerAttributes** — per-gameweek attributes: FPL price, position, team, and
  availability (`news`, `chance_of_playing_next_round`, `return_gameweek`) as it was
  in that gameweek. Everything that needs to know whether a player is available reads
  these availability columns, for past seasons as well as the current one.
  Rows filled from the live API also have what only the live API gives: FPL's `status`
  code (available, doubtful, injured, suspended or unavailable), the set-piece orders
  (`penalties_order`, `direct_freekicks_order`, `corners_and_indirect_freekicks_order`),
  FPL's own expected points, `fpl_expected_points` (the API's `ep_next`), and the date
  the player joined their club, `team_join_date`. These are empty for past seasons and
  for gameweeks the database was built after.
  Managers are included too, with position `MNG`, but AIrsenal doesn't model them.
  Code that reads a position checks `Position.is_modelled`, so managers are left out of
  the data the models are fitted to and are not given predictions.
- **PlayerRisk** — things known in advance that will, or might, make a player miss a
  gameweek. For the current season these are the FPL API's `scout_risks`, such as a loanee
  who can't face their parent club. The API removes them after the gameweek, so they are
  also saved every day (`player_risks_history_yyyy.csv`, from gameweek 17 of 2627), and
  the last ones saved before the deadline are used for past gameweeks. Before that, loan
  restrictions are from the packaged absences, as are international tournaments in every
  past season.
- **PlayerScore** — per-match stats: points, goals, goals conceded, assists, bonus,
  minutes and others, including the expected goals and assists the FPL API has recorded
  since 2223, and whether the player started (`starts`) since 2526. Both xG models get a team's expected goals by summing its players' values.
  `news` and `chance_of_playing` are the player's availability on the morning of the
  match, which is used to leave matches a player missed while unavailable out of their
  recent minutes.

**Squad and AIrsenal data**

- **Transaction** — every player bought and sold in your FPL team, with price and
  gameweek. This determines your starting squad and budget for an optimisation.
  Two flags describe each row:
  - `free_hit`: the change only lasted one gameweek, so it is skipped when the squad
    is rebuilt.
  - `counts_as_transfer`: 0 for the fifteen players you started with, and for anything
    bought on a wildcard or free hit.

  `get_free_transfers` uses `counts_as_transfer` to work out how many free transfers
  each gameweek starts with. The two cases where it is 0 are treated differently. After
  the initial squad is picked, the count starts at one in the following gameweek. A
  wildcard or free hit keeps the count where it was: you keep the free transfers you
  had, but don't gain one for that gameweek.
- **PlayerPrediction** — predicted points per player per fixture from a prediction run.
- **OptimizationRun** — one row per optimisation run, including runs that recommend no
  transfers. `airsenal apply` only uses the latest run for your team.
- **TransferSuggestion** — recommended transfers from an optimisation run, with one row
  per player bought or sold. They have the same `timestamp` as their run.

### Interacting with the FPL API

All reads from the FPL API go through `FPLDataFetcher` in `airsenal.remote.fpl_api`.
It's used to set up and update the database, to read the state of your own team, and by
`airsenal apply`. Prediction doesn't use it: availability comes from the database.

### Data sanity checks

`airsenal db check` runs `run_all_checks` in `airsenal.ingest.checks`, which checks that:

- Every season has 20 teams, 3 of them newly promoted, and 380 fixtures.
- Players are assigned to one of the two teams in each fixture they appear in.
- 11 to 14 players appear for each team in each fixture. This fails for the end of the
  1920 season, when 5 substitutes were allowed.
- Player goals and own goals sum to the final score for each team.
- Assists are no more than goals.
- Goals conceded match goals scored by the opponent.

## Player points predictions

The default points model is `ComponentPointsModel` in
`airsenal.prediction.points_models`. It is built from:

1. A team model, which predicts the probability of each team scoring each possible
   number of goals in each match.
2. A player model, which predicts each player's share of their team's goals: the chance
   they score or assist any one of them.
3. A minutes model, which predicts how long each player is on the pitch.
4. The point components, which turn those predictions into FPL points.

For background on the modelling, see
[the AIrsenal write-up](https://www.turing.ac.uk/news/airsenal).

There are two kinds of team and player model: ones fitted to expected goals (xG), and
ones fitted to actual goals. The xG models are the default, but they can only be used
from 2223 onwards, when the FPL API began recording expected goals. For earlier
seasons, use the goals-based models.

- **Team models.** The default, `xg`, rates each team's attack and defence from the
  expected goals in past matches, and uses a Conway-Maxwell-Poisson distribution to
  turn that into probabilities for each number of goals. `extended` and `neutral` are
  Dixon-Coles models from the [bpl](https://github.com/anguswilliams91/bpl-next)
  package, fitted to actual goals.
- **Player models** (in `airsenal.prediction.player_models`) divide a team's goals
  between its players. The default, `xg`, fits a Dirichlet distribution to which
  players were *expected* to score and assist. `conjugate` is the same model fitted to
  who actually scored and assisted.

Each model is its own module, and implements one of the protocols in
`airsenal.prediction.protocols`.

### How predicted points are calculated

First, the team model, player model, minutes model and any point components that need
fitting are fitted using the data available at the first gameweek being predicted. The team model
then predicts goal probabilities for every fixture in the gameweeks being predicted.

**Minutes and availability**

The minutes models are in `airsenal.prediction.minutes_models`. Each gives some possible
numbers of minutes for a player, and the probability of each. Points are predicted for
each of them and averaged. In each one, the probability of scoring, assisting or
conceding is scaled by the fraction of the match the player is assumed to play.

- The default, `weighted`, uses a player's last 20 matches, with more weight on recent
  ones, and their price if they have few matches. It also predicts the chance that a
  player with an injury or suspension will be available, from what happened to players
  with similar news in the past. See [minutes-models.md](minutes-models.md).
- `recent` treats a player's last few matches (one per gameweek being predicted, and at
  least three) as equally likely. If they haven't played that many this season, the gap
  is filled with their average minutes last season for the team they're at now. A player
  with a 50% or lower chance of playing (`Player.is_injured_or_suspended()` in
  `airsenal.db.models`, used by `is_absent` in `airsenal.prediction.minutes`) gets zero
  minutes until they are expected back.

Both also use the absences known in advance in the `PlayerRisk` table.

Availability works the same way for every season, because `PlayerAttributes` always has
the availability columns:

- For the gameweek being predicted, availability comes from the FPL API.
- For past gameweeks, it comes from the daily attributes history
  (`player_attributes_history_yyyy.csv`), as it was on the day of the gameweek's first
  match. Where the history doesn't cover a season or gameweek, it falls back to the
  absences scraped from Transfermarkt (`absences_yyyy.csv`).

Two gameweeks are involved: the gameweek the prediction is made in, and the gameweek of
the fixture. Only what was known at the first is used. An injury that happened later
hadn't happened yet when the prediction was made, so a replay of a past season must not
use it. Storing availability against the gameweek it was reported in is what
makes this possible. A low chance of playing with no return gameweek means the player
is out indefinitely, which is how the FPL API uses it.

**Appearance points** follow FPL's rule: 0 for not playing, 1 for under 60 minutes, 2
for 60 or more (`get_appearance_points` in `airsenal.game.scoring`).

**Attacking points** are calculated in `get_attacking_points()` in
`airsenal.prediction.point_components.attacking`, by:

1. Taking the probability of the team scoring each number of goals.
2. Listing the ways those goals could be split into ones the player scores, ones they
   assist, and ones they are not involved in.
3. Calculating the probability of each split from the player's shares.
4. Working out the FPL points each split is worth, using the points for a goal and an
   assist in the player's position (goalkeepers get 10 points for a goal).
5. Multiplying the probabilities by the points and summing.

**Defending points**, in `get_defending_points()` in
`airsenal.prediction.point_components.defending`:

- Clean sheet points, only for players expected to play 60 minutes or more: 4 points ×
  P(team concedes zero) for goalkeepers and defenders, 1 point for midfielders.
- Points lost for goals conceded, for goalkeepers and defenders only: 1 point per 2
  goals conceded, scaled by the fraction of the match the player is expected to play.
- Forwards score no defending points.

**The other components** each predict the player's past average for that part of the
game, shrunk towards the average for their position (or for all players, for cards).
Each can be switched off with a flag:

| Component | Module in `prediction/point_components/` | Flag | `n_prior` |
|---|---|---|---|
| Bonus points | `bonus.py` | `--no-bonus` | 30 |
| Yellow and red cards | `cards.py` | `--no-cards` | 30 |
| Goalkeeper saves | `saves.py` | `--no-saves` | 30 |
| Defensive contributions | `def_con.py` | `--no-def-con` | 5 |

`n_prior` is how many matches at the average are added to the player's own record, so a
larger value shrinks more. Defensive contributions need the least because a player's own
record says the most about them. A player with no history gets the average for their
position.

The values were chosen by predicting each gameweek from 5 onwards in 2425, 2526 and the
first 18 gameweeks of 2627, from the matches before it. This is the change in mean
squared error (x1000) from an `n_prior` of 10, where negative is better:

| `n_prior` | 5 | 10 | 20 | 30 | 50 | 100 |
|---|---|---|---|---|---|---|
| Bonus (60+ minutes) | +3.47 | 0 | -2.24 | **-2.81** | -2.68 | -1.25 |
| Cards | +0.66 | 0 | -0.36 | **-0.39** | -0.21 | +0.32 |
| Saves | +3.82 | 0 | -2.91 | -3.89 | **-4.16** | -3.00 |
| Defensive contributions (60+ minutes) | **-4.33** | 0 | +10.39 | +18.43 | +29.19 | +42.40 |

These are all around 1% of the component's error or less. The evidence is weakest for
saves, which has only 61 goalkeepers and no improvement in 2526, and defensive
contributions only have data from 2526. Weighting recent matches more was also tried. It
gained little once `n_prior` was tuned (0.6 for bonus, 0.7 for defensive contributions,
with an epsilon of 0.5), so it isn't implemented.

A component that is switched off isn't fitted and is left out of the total. Own goals,
penalties saved and penalties missed are not predicted.

**The final prediction**, in `ComponentPointsModel.predict()`, is the sum of all the
components above, each averaged over the minutes values the player might play.
A player's predicted points for a *gameweek* is the sum over all their team's fixtures in
it: two in a double gameweek, none in a blank.
