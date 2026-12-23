"""
A small but complete database, for testing the whole pipeline.

It is created here rather than loaded from CSV, so there are no files to update when
the schema changes.

There are eight teams, enough players for more than two squads, results from two past
seasons to fit the models, and three future gameweeks to predict. Nothing is random, so
the database is always the same.
"""

import random
from datetime import date, timedelta

import pytest
from sqlalchemy import create_engine, delete, select
from sqlalchemy.orm import Session, sessionmaker

from airsenal.db.models import (
    Base,
    FifaTeamRating,
    Fixture,
    Player,
    PlayerAttributes,
    PlayerPrediction,
    PlayerScore,
    Result,
    Team,
)
from airsenal.db.session import configure_database
from airsenal.game.enums import Position
from airsenal.game.season import CURRENT_SEASON, get_past_seasons, sort_seasons
from airsenal.prediction.player_models import (
    PLAYER_MODELS,
    NumpyroPlayerConfig,
    NumpyroPlayerModel,
)
from airsenal.prediction.protocols import PlayerModel

# This must be the real current season, as `next_gameweek()` looks for its fixtures in
# this database. Only the past seasons have been played, so the next gameweek is
# FUTURE_GAMEWEEKS[0].
SEASON = CURRENT_SEASON
PAST_SEASONS = sort_seasons(get_past_seasons(2), desc=False)
TEAMS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH"]
GAMEWEEKS_PER_PAST_SEASON = 8
FUTURE_GAMEWEEKS = [1, 2, 3]
# The predictions added by the `random_predictions` fixture.
RANDOM_POINTS_TAG = "random_points"

# Enough players in each position for a legal squad (2/5/5/3) and transfers, with no
# more than three players per team.
SQUAD_SHAPE = {Position.GKP: 8, Position.DEF: 16, Position.MID: 16, Position.FWD: 8}

BASE_PRICE = {Position.GKP: 40, Position.DEF: 40, Position.MID: 50, Position.FWD: 60}
PRICE_STEP = {Position.GKP: 2, Position.DEF: 3, Position.MID: 5, Position.FWD: 6}

FIRST_DATE = date(2024, 8, 10)


def _players() -> list[tuple[int, str, Position, str, int]]:
    """(player_id, name, position, team, price) for every player."""
    rows = []
    player_id = 0
    for position, count in SQUAD_SHAPE.items():
        for i in range(count):
            team = TEAMS[i % len(TEAMS)]
            # a range of prices, so the optimiser has cheap and expensive options
            price = BASE_PRICE[position] + PRICE_STEP[position] * (i % 5)
            rows.append((player_id, f"{position}_{i}", position, team, price))
            player_id += 1
    return rows


def _round_robin(gameweek: int) -> list[tuple[str, str]]:
    """Four fixtures pairing all eight teams, rotated by gameweek."""
    rotated = [
        TEAMS[0],
        *TEAMS[1:][(gameweek - 1) % 7 :],
        *TEAMS[1:][: (gameweek - 1) % 7],
    ]
    half = len(rotated) // 2
    return list(zip(rotated[:half], reversed(rotated[half:]), strict=True))


def _build(session: Session) -> None:
    for season in [*PAST_SEASONS, SEASON]:
        for i, name in enumerate(TEAMS):
            session.add(
                Team(name=name, full_name=f"{name} FC", season=season, team_id=i + 1)
            )
            # the team model uses these as covariates, so every season needs them
            session.add(
                FifaTeamRating(
                    season=season,
                    team=name,
                    att=70 + i,
                    defn=70 + (i + 3) % 8,
                    mid=70 + (i + 5) % 8,
                    ovr=70 + (i + 1) % 8,
                )
            )

    players = _players()
    for player_id, name, _position, _team, _price in players:
        session.add(Player(player_id=player_id, fpl_api_id=player_id, name=name))

    for season in [*PAST_SEASONS, SEASON]:
        gameweeks = (
            range(1, GAMEWEEKS_PER_PAST_SEASON + 1)
            if season != SEASON
            else FUTURE_GAMEWEEKS
        )
        for player_id, _name, position, team, price in players:
            for gameweek in gameweeks:
                session.add(
                    PlayerAttributes(
                        player_id=player_id,
                        season=season,
                        gameweek=gameweek,
                        price=price,
                        team=team,
                        position=str(position),
                    )
                )

    fixture_id = 0
    result_id = 0
    match_day = FIRST_DATE
    for season in [*PAST_SEASONS, SEASON]:
        played = season != SEASON
        gameweeks = (
            range(1, GAMEWEEKS_PER_PAST_SEASON + 1) if played else FUTURE_GAMEWEEKS
        )
        if not played:
            # `next_gameweek()` uses these dates, so start from tomorrow
            match_day = date.today() + timedelta(days=1)
        for gameweek in gameweeks:
            for home, away in _round_robin(gameweek):
                fixture_id += 1
                match_day += timedelta(days=1)
                fixture = Fixture(
                    fixture_id=fixture_id,
                    date=match_day.isoformat(),
                    gameweek=gameweek,
                    home_team=home,
                    away_team=away,
                    season=season,
                    tag="e2e",
                )
                session.add(fixture)
                if not played:
                    continue

                result_id += 1
                # small scores that change each gameweek, so the team model has
                # something to fit
                home_score = (gameweek + fixture_id) % 4
                away_score = (gameweek + fixture_id) % 3
                session.add(
                    Result(
                        result_id=result_id,
                        fixture_id=fixture_id,
                        home_score=home_score,
                        away_score=away_score,
                    )
                )
                _add_player_scores(
                    session,
                    players,
                    fixture,
                    result_id,
                    home,
                    away,
                    home_score,
                    away_score,
                )
    session.commit()


def _add_player_scores(
    session: Session,
    players: list[tuple[int, str, Position, str, int]],
    fixture: Fixture,
    result_id: int,
    home: str,
    away: str,
    home_score: int,
    away_score: int,
) -> None:
    for player_id, _name, position, team, _price in players:
        if team not in (home, away):
            continue
        opponent = away if team == home else home
        scored = home_score if team == home else away_score
        conceded = away_score if team == home else home_score
        # The same players always score and assist, so the player model has something
        # to fit. NumpyroPlayerModel can't be fitted for a position with no goals or
        # no assists, as its Dirichlet prior would have a zero concentration, so these
        # are chosen to give at least one scorer and one assister in each position.
        scorer = player_id % 3 == 0 if position is Position.FWD else player_id % 7 == 1
        assister = (
            player_id % 4 == 0 if position is Position.MID else player_id % 11 == 0
        )
        goals = scored if scorer else 0
        # never both in the same match: if goals + assists is more than the team's
        # goals, `neither` is negative and process_player_data sets the row to zero
        assists = scored if assister and not scorer else 0
        session.add(
            PlayerScore(
                player_id=player_id,
                result_id=result_id,
                fixture_id=fixture.fixture_id,
                player_team=team,
                opponent=opponent,
                minutes=90 if player_id % 5 else 45,
                goals=goals,
                assists=assists,
                # based on the goals, so the expected goals models have
                # something to fit
                expected_goals=0.1 + 0.4 * goals,
                expected_assists=0.1 + 0.3 * assists,
                conceded=conceded,
                bonus=1 if goals else 0,
                points=2 + 4 * goals + 3 * assists,
                clean_sheets=int(conceded == 0),
                bps=10 + goals,
                saves=0,
                yellow_cards=0,
                red_cards=0,
                own_goals=0,
                penalties_saved=0,
                penalties_missed=0,
            )
        )


@pytest.fixture(scope="session")
def pipeline_db(tmp_path_factory):
    """
    A small, complete database, created once and shared by the e2e tests.

    The package's default session also uses it, instead of the database for the unit
    tests.
    """
    path = tmp_path_factory.mktemp("e2e") / "pipeline.db"
    connection_string = f"sqlite:///{path}"
    engine = create_engine(connection_string)
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    with factory() as session:
        _build(session)

    configure_database(connection_string)
    try:
        with factory() as session:
            yield session
    finally:
        configure_database(None)


@pytest.fixture(scope="module")
def random_predictions(pipeline_db):
    """Different predicted points for every player and gameweek, with some zeros."""
    rng = random.Random(1)
    fixtures = pipeline_db.scalars(
        select(Fixture).where(Fixture.season == SEASON)
    ).all()
    teams = dict(
        pipeline_db.execute(
            select(PlayerAttributes.player_id, PlayerAttributes.team).where(
                PlayerAttributes.season == SEASON, PlayerAttributes.gameweek == 1
            )
        ).all()
    )
    for player_id in pipeline_db.scalars(select(Player.player_id)).all():
        for fixture in fixtures:
            if teams[player_id] in (fixture.home_team, fixture.away_team):
                pipeline_db.add(
                    PlayerPrediction(
                        player_id=player_id,
                        fixture_id=fixture.fixture_id,
                        predicted_points=max(0, rng.uniform(-1, 8)),
                        tag=RANDOM_POINTS_TAG,
                    )
                )
    pipeline_db.commit()
    yield pipeline_db
    # other tests use the same database
    pipeline_db.execute(
        delete(PlayerPrediction).where(PlayerPrediction.tag == RANDOM_POINTS_TAG)
    )
    pipeline_db.commit()


# MCMC takes minutes with the default number of samples. These tests only check that the
# models can be fitted and used, so a few samples are enough.
SLOW_PLAYER_MODELS = {
    "numpyro": lambda: NumpyroPlayerModel(
        NumpyroPlayerConfig(n_warmup=20, n_samples=40)
    )
}


def build_player_model_for_test(name: str) -> PlayerModel:
    """Create a player model by name, with fewer samples if it is slow to fit."""
    if name in SLOW_PLAYER_MODELS:
        return SLOW_PLAYER_MODELS[name]()
    return PLAYER_MODELS[name]()
