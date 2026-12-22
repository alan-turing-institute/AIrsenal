"""
Adding absences from the packaged CSV files to the attributes table.

The dates of each absence are converted to gameweeks (from the first gameweek missed up
to, but not including, the one they returned in). These are saved in `PlayerAttributes`,
so that `Player.is_injured_or_suspended` also works for past seasons.
"""

import csv
from contextlib import contextmanager

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from airsenal.core.caching import clear_query_caches
from airsenal.core.data_files import absences_file
from airsenal.db.models import Base, Fixture, Player, PlayerAttributes
from airsenal.ingest.absences import get_availability_from_absences
from airsenal.ingest.attributes_history import Availability
from airsenal.ingest.player_attributes import set_availability

TEST_SEASON = "2425"
TEAM = "ARS"
# One fixture per gameweek, a week apart.
GAMEWEEK_DATES = {
    1: "2025-08-16T14:00:00Z",
    2: "2025-08-23T14:00:00Z",
    3: "2025-08-30T14:00:00Z",
    4: "2025-09-06T14:00:00Z",
}
# The columns of the packaged absences_yyyy.csv files. "days" and "games" are from
# Transfermarkt and are not used.
ABSENCE_CSV_COLUMNS = (
    "season",
    "details",
    "from",
    "until",
    "days",
    "games",
    "reason",
    "player",
    "url",
)


@contextmanager
def _session(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path}/absences.db")
    Base.metadata.create_all(engine)
    dbsession = sessionmaker(bind=engine)()
    try:
        yield dbsession
    finally:
        dbsession.close()


def _add_player(dbsession, player_id, name, gameweeks=tuple(GAMEWEEK_DATES)):
    """Add a player who is available in each of `gameweeks`."""
    player = Player()
    player.player_id = player_id
    player.fpl_api_id = player_id
    player.name = name
    dbsession.add(player)

    for gameweek in gameweeks:
        attributes = PlayerAttributes()
        attributes.player = player
        attributes.player_id = player_id
        attributes.season = TEST_SEASON
        attributes.gameweek = gameweek
        attributes.price = 50
        attributes.team = TEAM
        attributes.position = "MID"
        dbsession.add(attributes)
    return player


@pytest.fixture
def dbsession(tmp_path):
    # Gameweeks and dates are cached (see core/caching.py), so may be from another
    # test's database.
    clear_query_caches()
    with _session(tmp_path) as dbsession:
        for gameweek, date in GAMEWEEK_DATES.items():
            fixture = Fixture()
            fixture.date = date
            fixture.gameweek = gameweek
            fixture.home_team = TEAM
            fixture.away_team = "CHE"
            fixture.season = TEST_SEASON
            fixture.tag = "test"
            dbsession.add(fixture)
        dbsession.commit()
        yield dbsession
    clear_query_caches()


def _write_absence_csv(path, date_from, date_until, player="Bob"):
    """Create an absences file with one absence."""
    with open(path, "w", newline="") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=ABSENCE_CSV_COLUMNS)
        writer.writeheader()
        writer.writerow(
            {
                "season": TEST_SEASON,
                "details": "Knee injury",
                "from": date_from,
                "until": date_until,
                "days": "",
                "games": "",
                "reason": "injury",
                "player": player,
                "url": "",
            }
        )
    return path


def _load(dbsession, path):
    """Load the csv and add its absences to the attributes table."""
    availability = get_availability_from_absences(TEST_SEASON, dbsession, path)
    set_availability(availability, TEST_SEASON, dbsession)


def _unavailable_gameweeks(player, gameweeks=tuple(GAMEWEEK_DATES)):
    """The gameweeks this player is unavailable for."""
    return [
        gameweek
        for gameweek in gameweeks
        if player.is_injured_or_suspended(TEST_SEASON, gameweek, gameweek)
    ]


# ------------------------------------------------- resolving the csv row ---


@pytest.mark.parametrize(
    ("date_from", "expected_gameweek_from", "why"),
    [
        ("2025-08-22", 2, "the day before their team plays, so gameweek 2 is missed"),
        ("2025-08-23", 3, "their team's matchday, so they played it and miss from 3"),
        ("2025-08-24", 3, "the day after, so gameweek 2 was played and 3 is missed"),
    ],
)
def test_the_first_gameweek_missed_is_the_first_one_kicking_off_after_it_began(
    dbsession, tmp_path, date_from, expected_gameweek_from, why
):
    """
    A player who gets injured on a matchday was available for that match.

    `date_from` is the date they were injured, not the first match they missed. So a
    player injured during Saturday's match was available for it, but one ruled out on
    the Friday was not.
    """
    player = _add_player(dbsession, 1, "Bob")
    dbsession.commit()
    path = _write_absence_csv(tmp_path / "a.csv", date_from, "2025-09-06")

    _load(dbsession, path)

    assert _unavailable_gameweeks(player) == list(range(expected_gameweek_from, 4)), why


def test_an_absence_beginning_on_the_last_matchday_covers_nothing(dbsession, tmp_path):
    """
    There are no more matches for the player to miss.

    The last match should not be marked as missed, as the player was available for it.
    """
    player = _add_player(dbsession, 1, "Bob")
    dbsession.commit()
    # gameweek 4 is the last one with a fixture in this database
    path = _write_absence_csv(tmp_path / "a.csv", "2025-09-06", "")

    _load(dbsession, path)

    assert _unavailable_gameweeks(player) == []


def test_an_absence_ending_after_the_season_covers_the_rest_of_it(dbsession, tmp_path):
    """
    A player who returns after the last fixture misses the rest of the season.

    For example, due to a long injury or a transfer out of the league.
    """
    player = _add_player(dbsession, 1, "Bob")
    dbsession.commit()
    # the last fixture in this database is gameweek 4, on 2025-09-06
    path = _write_absence_csv(tmp_path / "a.csv", "2025-08-17", "2026-05-24")

    _load(dbsession, path)

    assert _unavailable_gameweeks(player) == [2, 3, 4]
    attributes = dbsession.scalars(
        select(PlayerAttributes).where(PlayerAttributes.gameweek == 2)
    ).one()
    assert attributes.return_gameweek == 5


def test_an_absence_with_no_end_date_lasts_the_rest_of_the_season(dbsession, tmp_path):
    """
    A blank end date means the player did not return that season.

    The packaged files are all for seasons that have finished.
    """
    player = _add_player(dbsession, 1, "Bob")
    dbsession.commit()
    path = _write_absence_csv(tmp_path / "a.csv", "2025-08-17", "")

    _load(dbsession, path)

    assert _unavailable_gameweeks(player) == [2, 3, 4]


def test_a_player_is_found_under_a_differently_spelled_name(dbsession, tmp_path):
    """For example, the FPL API includes family names that Transfermarkt doesn't."""
    player = _add_player(dbsession, 1, "Matheus Santos Carneiro da Cunha")
    dbsession.commit()
    path = _write_absence_csv(
        tmp_path / "a.csv", "2025-08-17", "2025-09-06", player="Matheus Cunha"
    )

    _load(dbsession, path)

    assert _unavailable_gameweeks(player) == [2, 3]


def test_a_name_that_fits_two_players_is_not_guessed_at(dbsession, tmp_path):
    """It is better to skip an absence than give it to the wrong player."""
    ward = _add_player(dbsession, 1, "Danny Ward")
    daniel = _add_player(dbsession, 2, "Daniel Ward")
    dbsession.commit()
    path = _write_absence_csv(
        tmp_path / "a.csv", "2025-08-17", "2025-09-06", player="Dan Ward"
    )

    _load(dbsession, path)

    assert _unavailable_gameweeks(ward) == []
    assert _unavailable_gameweeks(daniel) == []


def test_the_importer_resolves_the_packaged_path():
    assert absences_file(TEST_SEASON).name == f"absences_{TEST_SEASON}.csv"


def test_overlapping_absences_keep_the_one_that_lasts_longest(dbsession, tmp_path):
    """If two absences overlap, the player is out until the later return date."""
    _add_player(dbsession, 1, "Bob")
    dbsession.commit()
    path = tmp_path / "a.csv"
    with open(path, "w", newline="") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=ABSENCE_CSV_COLUMNS)
        writer.writeheader()
        for details, date_until in [("Knock", "2025-08-30"), ("Knee", "2026-05-24")]:
            writer.writerow(
                {
                    "season": TEST_SEASON,
                    "details": details,
                    "from": "2025-08-17",
                    "until": date_until,
                    "days": "",
                    "games": "",
                    "reason": "injury",
                    "player": "Bob",
                    "url": "",
                }
            )

    availability = get_availability_from_absences(TEST_SEASON, dbsession, path)

    assert availability[(1, 2)] == Availability(
        news="Knee", chance_of_playing_next_round=0, return_gameweek=5
    )


def test_a_missing_absences_file_is_not_an_error(dbsession, tmp_path):
    """There is only a file for seasons that have been scraped."""
    assert (
        get_availability_from_absences(TEST_SEASON, dbsession, tmp_path / "nope.csv")
        == {}
    )


# ------------------------------------------- writing it onto the table ---


def _set_absent(dbsession, player_id, gameweek_from, gameweek_until):
    """Mark a player as absent from `gameweek_from` until before `gameweek_until`."""
    set_availability(
        {
            (player_id, gameweek): Availability(
                news="Knee injury",
                chance_of_playing_next_round=0,
                return_gameweek=gameweek_until,
            )
            for gameweek in range(gameweek_from, gameweek_until)
        },
        TEST_SEASON,
        dbsession,
    )


@pytest.fixture
def absence_db(dbsession):
    """A past-season database with one player who has a row in every gameweek."""
    _add_player(dbsession, 1, "Absent")
    dbsession.commit()
    return dbsession


def test_a_player_is_absent_from_the_first_gameweek_they_miss(absence_db):
    """
    A player is unavailable from the first gameweek they miss.

    Their recent minutes won't show that they are out, as they are all from before the
    absence.
    """
    _set_absent(absence_db, 1, gameweek_from=1, gameweek_until=4)
    player = absence_db.get(Player, 1)

    assert player.is_injured_or_suspended(TEST_SEASON, 1, 1)
    assert player.is_injured_or_suspended(TEST_SEASON, 2, 2)
    assert player.is_injured_or_suspended(TEST_SEASON, 3, 3)
    # they are available again in the return gameweek
    assert not player.is_injured_or_suspended(TEST_SEASON, 4, 4)


def test_an_absence_ending_the_week_it_began_covers_nothing(absence_db):
    """
    An absence that starts and ends in the same gameweek doesn't miss any matches.

    This happens when a player is injured but is back before their team plays again.
    """
    _set_absent(absence_db, 1, gameweek_from=2, gameweek_until=2)
    player = absence_db.get(Player, 1)

    assert not player.is_injured_or_suspended(TEST_SEASON, 2, 2)


def test_an_absence_that_has_not_begun_is_not_known_yet(absence_db):
    """
    A replay should not know about injuries that haven't happened yet.

    So a player is only unavailable if they were injured by the gameweek being planned
    from.
    """
    _set_absent(absence_db, 1, gameweek_from=3, gameweek_until=4)
    player = absence_db.get(Player, 1)

    # planning from gameweek 1, before the injury
    assert not player.is_injured_or_suspended(TEST_SEASON, 1, 3)


def test_an_absence_already_under_way_rules_out_the_gameweeks_it_covers(absence_db):
    """An injured player is unavailable until the gameweek they return."""
    _set_absent(absence_db, 1, gameweek_from=2, gameweek_until=4)
    player = absence_db.get(Player, 1)

    assert player.is_injured_or_suspended(TEST_SEASON, 2, 2)
    assert player.is_injured_or_suspended(TEST_SEASON, 2, 3)
    # they are available in the return gameweek
    assert not player.is_injured_or_suspended(TEST_SEASON, 2, 4)


def test_an_absence_already_over_rules_out_nothing(absence_db):
    """The player came back before the gameweek being planned from."""
    _set_absent(absence_db, 1, gameweek_from=1, gameweek_until=3)
    player = absence_db.get(Player, 1)

    assert not player.is_injured_or_suspended(TEST_SEASON, 4, 4)


def test_a_gameweek_with_no_attributes_row_gets_one(dbsession):
    """
    A new row is added if the player has no attributes for the first gameweek missed.

    `player_details` only has gameweeks when the player was at a Premier League club, so
    there are gaps for players who joined or left during the season. One row is enough,
    as `Player.get_gameweek_attributes` uses the nearest gameweek.
    """
    _add_player(dbsession, 1, "Arriving", gameweeks=(3, 4))
    dbsession.commit()

    _set_absent(dbsession, 1, gameweek_from=1, gameweek_until=3)
    player = dbsession.get(Player, 1)

    added = dbsession.scalars(
        select(PlayerAttributes).where(PlayerAttributes.gameweek == 1)
    ).one()
    assert added.chance_of_playing_next_round == 0
    assert added.return_gameweek == 3
    # price, team and position are copied from the nearest gameweek
    assert (added.price, added.team, added.position) == (50, TEAM, "MID")
    assert player.is_injured_or_suspended(TEST_SEASON, 1, 1)
    assert not player.is_injured_or_suspended(TEST_SEASON, 3, 3)


def test_a_player_with_no_attributes_at_all_is_skipped(dbsession):
    """A row can't be added as there is no price, team or position to copy."""
    player = Player()
    player.player_id = 1
    player.name = "Never Here"
    dbsession.add(player)
    dbsession.commit()

    _set_absent(dbsession, 1, gameweek_from=1, gameweek_until=3)

    assert dbsession.scalars(select(PlayerAttributes)).all() == []
