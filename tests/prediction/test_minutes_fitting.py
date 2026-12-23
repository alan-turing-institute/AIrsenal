"""
Tests for fitting the weighted minutes model, using made-up seasons.

Every player starts every match, unless they are given a flag or have just joined.
"""

from datetime import date, timedelta

import pytest
from sqlalchemy import create_engine, delete, update
from sqlalchemy.orm import Session

from airsenal.db.models import (
    Base,
    Fixture,
    Player,
    PlayerAttributes,
    PlayerRisk,
    PlayerScore,
)
from airsenal.game.enums import Position
from airsenal.prediction.minutes_models import (
    WeightedMinutesConfig,
    WeightedMinutesModel,
)
from airsenal.prediction.minutes_models.fitting import Flag, get_flag
from airsenal.prediction.minutes_models.history import MinutesHistory
from airsenal.prediction.protocols import MinutesRequest

SEASONS = ["2324", "2425"]
N_GAMEWEEKS = 10
N_PLAYERS = 60
# players from this one on are new in the second season
FIRST_NEW_PLAYER = 40
FLAGGED_GAMEWEEK = 6
NO_PRIOR = WeightedMinutesConfig(availability_prior_matches=0.001)


def _is_flagged(player_id, season, gameweek):
    return season == "2425" and gameweek == FLAGGED_GAMEWEEK and player_id < 20


def _minutes(player_id, season, gameweek):
    if _is_flagged(player_id, season, gameweek):
        return 90 if player_id < 12 else 0  # 60% of them play
    if player_id >= FIRST_NEW_PLAYER:
        return 90 if player_id % 2 else 0  # only the expensive ones play
    return 90


@pytest.fixture
def session():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add_all(
            Player(player_id=i, fpl_api_id=i, name=f"Player {i}")
            for i in range(N_PLAYERS)
        )
        for season in SEASONS:
            for gameweek in range(1, N_GAMEWEEKS + 1):
                fixture = Fixture(
                    gameweek=gameweek,
                    date=str(date(2000 + int(season[:2]), 8, 1) + timedelta(gameweek)),
                    home_team="AAA",
                    away_team="BBB",
                    season=season,
                    tag="test",
                )
                session.add(fixture)
                session.flush()
                for i in range(N_PLAYERS if season == "2425" else FIRST_NEW_PLAYER):
                    flagged = _is_flagged(i, season, gameweek)
                    session.add(
                        PlayerAttributes(
                            player_id=i,
                            season=season,
                            gameweek=gameweek,
                            price=70 if i % 2 else 40,
                            team="AAA",
                            position=Position.DEF,
                            chance_of_playing_next_round=75 if flagged else None,
                        )
                    )
                    session.add(
                        PlayerScore(
                            player_id=i,
                            fixture_id=fixture.fixture_id,
                            result_id=fixture.fixture_id,
                            player_team="AAA",
                            opponent="BBB",
                            points=0,
                            goals=0,
                            assists=0,
                            bonus=0,
                            conceded=0,
                            minutes=_minutes(i, season, gameweek),
                            yellow_cards=int(gameweek == 1 and i < 4),
                            chance_of_playing=75 if flagged else None,
                        )
                    )
        session.commit()
        yield session


def _fit(session, gameweek, config=NO_PRIOR):
    return WeightedMinutesModel(config).fit(gameweek, "2425", session).fitted


def test_availability_is_fitted_to_what_flagged_players_did(session):
    fitted = _fit(session, N_GAMEWEEKS + 1)
    assert fitted.availability[Flag.CHANCE_75][0].share == pytest.approx(0.6, abs=0.01)
    # all of them played after that
    assert fitted.availability[Flag.CHANCE_75][1].share == pytest.approx(1.0, abs=0.01)
    assert fitted.availability[Flag.FIT][0].share == pytest.approx(1.0, abs=0.01)


def test_flags_without_data_use_stated_chance(session):
    fitted = _fit(session, FLAGGED_GAMEWEEK)
    for flag, chance in (
        (Flag.CHANCE_75, 0.75),
        (Flag.CHANCE_50, 0.5),
        (Flag.CHANCE_25, 0.25),
        (Flag.OUT, 0.0),
        # the 0% is for this gameweek, and they are due back by the next one
        (Flag.RETURNED, 0.0),
    ):
        assert fitted.availability[flag][0].share == pytest.approx(chance, abs=0.01)
    assert fitted.availability[Flag.RETURNED][1].share == pytest.approx(1.0, abs=0.01)


def test_prior_matters_less_with_more_data(session):
    weak, strong = (
        _fit(
            session,
            N_GAMEWEEKS + 1,
            WeightedMinutesConfig(availability_prior_matches=n),
        )
        .availability[Flag.CHANCE_75][0]
        .share
        for n in (1, 1000)
    )
    assert 0.6 < weak < 0.65
    assert 0.7 < strong < 0.75


def test_only_uses_matches_before_the_gameweek(session):
    """Including the gameweek itself, which hasn't been played when predicting it."""
    before = _fit(session, FLAGGED_GAMEWEEK)
    for score in session.query(PlayerScore).join(Fixture):
        if score.fixture.season == "2425" and score.fixture.gameweek >= (
            FLAGGED_GAMEWEEK
        ):
            score.minutes = 13
            score.yellow_cards = 1
    session.commit()
    after = _fit(session, FLAGGED_GAMEWEEK)
    assert after.availability == before.availability
    assert after.yellow_cards_per_minute == before.yellow_cards_per_minute
    assert (after.new_players.minutes == before.new_players.minutes).all()
    assert (after.new_players.coefficients == before.new_players.coefficients).all()


def test_yellow_card_rate(session):
    fitted = _fit(session, 1)
    minutes = 90 * FIRST_NEW_PLAYER * N_GAMEWEEKS
    assert fitted.yellow_cards_per_minute == pytest.approx(4 / minutes)


def _expected_minutes(model, session, player_id, gameweek):
    return model.predict(
        MinutesRequest(
            player=session.get(Player, player_id),
            root_gameweek=gameweek,
            fixture_gameweek=gameweek,
            season="2425",
            n_gameweeks=1,
            dbsession=session,
        )
    ).expected_minutes


def test_new_players_are_predicted_from_price(session):
    model = WeightedMinutesModel().fit(N_GAMEWEEKS + 1, "2425", session)
    cheap = _expected_minutes(model, session, FIRST_NEW_PLAYER, 1)
    expensive = _expected_minutes(model, session, FIRST_NEW_PLAYER + 1, 1)
    assert cheap < 20
    assert expensive > 70


def test_new_players_without_an_earlier_season(session):
    """Everyone's minutes are used if we don't know which players were new."""
    history = MinutesHistory(N_GAMEWEEKS + 1, "2324", session)
    assert history.first_season == "2324"
    model = WeightedMinutesModel().fit(1, "2425", session)
    assert _expected_minutes(model, session, FIRST_NEW_PLAYER, 1) > 45


def test_new_player_is_compared_with_others_at_their_team(session):
    session.execute(
        update(PlayerAttributes)
        .where(PlayerAttributes.player_id == 1, PlayerAttributes.gameweek == 3)
        .values(price=130)
    )
    history = MinutesHistory(5, "2425", session)
    assert history.before(3, 2, "2425").highest_team_price == 70
    assert history.before(3, 3, "2425").highest_team_price == 130
    assert history.before(3, 3, "2425").lowest_price == 40


def test_absences_known_in_advance_are_not_used(session):
    """As the model already predicts zero minutes for them."""
    gameweek = 3
    for score in session.query(PlayerScore).join(Fixture):
        if (
            score.player_id < FIRST_NEW_PLAYER
            and score.fixture.season == "2425"
            and score.fixture.gameweek == gameweek
        ):
            score.minutes = 0
    session.commit()
    unexplained = _fit(session, gameweek + 1).availability[Flag.FIT][0].share
    session.add_all(
        PlayerRisk(
            player_id=i,
            season="2425",
            gameweek=gameweek,
            property="international_duty",
        )
        for i in range(FIRST_NEW_PLAYER)
    )
    session.commit()
    known = _fit(session, gameweek + 1).availability[Flag.FIT][0].share
    assert known > unexplained + 0.02


def test_empty_database():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as empty:
        fitted = _fit(empty, 1, WeightedMinutesConfig())
    for flag, chance in ((Flag.FIT, 1.0), (Flag.CHANCE_75, 0.75)):
        assert [x.after_missing(5) for x in fitted.availability[flag]] == [
            pytest.approx(chance, abs=1e-4)
        ] * 4
    assert fitted.yellow_cards_per_minute == 0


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
    assert get_flag(chance, return_gameweek, gameweek=10) is expected


def test_history_only_has_what_was_known(session):
    """Attributes for the gameweek are known before it starts, but not matches."""
    history = MinutesHistory(FLAGGED_GAMEWEEK, "2425", session)
    player = history.before(0, FLAGGED_GAMEWEEK, "2425")
    assert player.chance == 75
    assert len(player.this_season) == FLAGGED_GAMEWEEK - 1
    assert len(player.last_season) == N_GAMEWEEKS
    assert history.before(0, FLAGGED_GAMEWEEK - 1, "2425").chance is None


def test_players_who_have_not_joined_are_not_in_the_history(session):
    joined = 4
    session.execute(
        delete(PlayerAttributes).where(
            PlayerAttributes.player_id == 0,
            PlayerAttributes.season == "2425",
            PlayerAttributes.gameweek < joined,
        )
    )
    assert (0, "2425") not in MinutesHistory(joined - 1, "2425", session)
    assert (0, "2425") in MinutesHistory(joined, "2425", session)


def test_matches_in_a_double_gameweek_are_ordered_by_date(session):
    first, second = session.query(Fixture).filter(
        Fixture.season == "2425", Fixture.gameweek.in_([1, 2])
    )
    # move the first into the second's gameweek, but after it
    first.gameweek, first.date = 2, "2024-12-31"
    for score in session.query(PlayerScore).filter_by(player_id=0):
        if score.fixture_id == first.fixture_id:
            score.minutes = 1
        if score.fixture_id == second.fixture_id:
            score.minutes = 2
    session.commit()
    player = MinutesHistory(3, "2425", session).before(0, 3, "2425")
    assert player.this_season.tolist() == [1, 2]


def _absent(session, player_ids, gameweeks, minutes_on_return):
    """Make players miss some gameweeks, and choose what they play in the next one."""
    for score in session.query(PlayerScore).filter(
        PlayerScore.player_id.in_(player_ids)
    ):
        if score.fixture.season != "2425":
            continue
        if score.fixture.gameweek in gameweeks:
            score.minutes, score.chance_of_playing = 0, 0
        if score.fixture.gameweek == gameweeks[-1] + 1:
            score.minutes = minutes_on_return
    session.execute(
        update(PlayerAttributes)
        .where(
            PlayerAttributes.player_id.in_(player_ids),
            PlayerAttributes.season == "2425",
            PlayerAttributes.gameweek.in_(gameweeks),
        )
        .values(chance_of_playing_next_round=0)
    )
    session.commit()


def test_matches_missed_are_counted_until_the_player_returns(session):
    _absent(session, [30], [3, 4], minutes_on_return=10)
    history = MinutesHistory(N_GAMEWEEKS, "2425", session)
    n_missed = [history.before(30, g, "2425").n_missed for g in range(1, 8)]
    assert n_missed == [0, 0, 0, 1, 2, 0, 0]


def test_matches_missed_are_not_when_the_player_was_available(session):
    for score in session.query(PlayerScore).filter_by(player_id=30):
        score.minutes = 0
    session.commit()
    history = MinutesHistory(N_GAMEWEEKS, "2425", session)
    assert history.before(30, 5, "2425").n_missed == 0


def test_fit_learns_that_minutes_are_lower_after_an_absence(session):
    before = _fit(session, FLAGGED_GAMEWEEK).availability[Flag.FIT][0]
    assert before.missed_exponent == pytest.approx(0, abs=0.01)

    _absent(session, range(20, 30), [2, 3, 4], minutes_on_return=45)
    after = _fit(session, FLAGGED_GAMEWEEK).availability[Flag.FIT][0]
    assert after.after_missing(0) == pytest.approx(1.0, abs=0.02)
    assert after.after_missing(3) == pytest.approx(0.5, abs=0.02)
