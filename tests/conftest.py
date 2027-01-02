import os
import random
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import mkdtemp

import pytest
from curl_cffi import requests as curl_requests
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

# Typer always uses colours on GitHub Actions, which adds ANSI escape codes to the
# output and breaks tests that search for text in it. Disable this so that tests behave
# the same locally and on GitHub Actions.
os.environ["_TYPER_FORCE_DISABLE_TERMINAL"] = "1"


from airsenal.core import env
from airsenal.core.logging import get_logger

logger = get_logger(__name__)

env.AIRSENAL_HOME = Path(mkdtemp())
# AIRSENAL_DB_FILE/URI/USER/PASSWORD are set when env.py is imported, from the user's
# real AIRSENAL_HOME or environment variables, so changing AIRSENAL_HOME above does not
# affect them. Reset them here so that tests use a new database in the temporary
# AIRSENAL_HOME, and never the user's real one.
env.AIRSENAL_DB_FILE = None
env.AIRSENAL_DB_URI = None
env.AIRSENAL_DB_USER = None
env.AIRSENAL_DB_PASSWORD = None

from airsenal.core.caching import clear_query_caches  # noqa: E402
from airsenal.db.models import (  # noqa: E402
    Base,
    Fixture,
    Player,
    PlayerAttributes,
)
from airsenal.db.session import get_session  # noqa: E402
from airsenal.game.mappings import alternative_team_names  # noqa: E402
from airsenal.game.season import CURRENT_SEASON  # noqa: E402

# All of the unit tests assume it is gameweek 1. `next_gameweek()` uses the fixtures in
# the default database, so fill it with a season of fixtures that haven't been played.
SUITE_GAMEWEEK = 1
MAX_GAMEWEEK = 38


def _fill_default_db_fixtures():
    """Add a season of unplayed fixtures to the default database."""
    dbsession = get_session()
    home, away = list(alternative_team_names.keys())[:2]
    tomorrow = datetime.now(UTC) + timedelta(days=1)
    for gameweek in range(SUITE_GAMEWEEK, MAX_GAMEWEEK + 1):
        dbsession.add(
            Fixture(
                fixture_id=gameweek,
                date=(tomorrow + timedelta(days=gameweek)).isoformat(),
                gameweek=gameweek,
                home_team=home,
                away_team=away,
                season=CURRENT_SEASON,
                tag="unit-tests",
            )
        )
    dbsession.commit()


_fill_default_db_fixtures()
from tests.dummy_data import dummy_players  # noqa: E402

TEST_PAST_SEASON = "2021"

testengine_dummy = create_engine(f"sqlite:///{env.AIRSENAL_HOME}/test.db")

testengine_past = create_engine(
    f"sqlite:///{os.path.dirname(__file__)}/data/testdata_1718_1819.db"
)


Base.metadata.create_all(testengine_dummy)

Base.metadata.bind = testengine_dummy


@contextmanager
def session_scope():
    """Provide a transactional scope around a series of operations."""
    db_session = sessionmaker(bind=testengine_dummy)
    testsession = db_session()
    try:
        yield testsession
        testsession.commit()
    except Exception:
        testsession.rollback()
        raise
    finally:
        testsession.close()


@contextmanager
def past_data_session_scope():
    """Provide a transactional scope around a series of operations."""
    db_session = sessionmaker(bind=testengine_past)
    testsession = db_session()
    try:
        yield testsession
        testsession.commit()
    except Exception:
        testsession.rollback()
        raise
    finally:
        testsession.close()


@pytest.fixture
def empty_db():
    """A session for a new database in memory, with every table but no rows."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    clear_query_caches()
    session = sessionmaker(bind=engine)()
    yield session
    session.close()
    engine.dispose()
    clear_query_caches()


@pytest.fixture(autouse=True)
def no_curl_requests(request, monkeypatch):
    """
    Fail any test that makes a request with curl_cffi, unless it is `live`.

    These are not blocked by `--disable-socket`, as libcurl doesn't use Python's
    `socket` module. All curl_cffi requests use `Session.request`, including
    `requests.get` and `requests.post`. `pytest.fail` raises a `BaseException`, so it
    isn't caught by any `except Exception` in the code being tested.
    """
    if request.node.get_closest_marker("live"):
        return

    def refuse(self, method, url, *args, **kwargs):
        pytest.fail(f"A test tried to reach the network: {method} {url}")

    monkeypatch.setattr(curl_requests.Session, "request", refuse)


def value_generator(index, position):
    """Make up a price for a dummy player, from its index and position."""
    if position == "GKP":
        value = 40 + index * random.randint(0, 5)
    elif position == "DEF":
        value = 40 + index * random.randint(5, 10)
    elif position == "MID":
        value = 50 + index * random.randint(10, 20)
    elif position == "FWD":
        value = 60 + index * random.randint(15, 20)
    return value


@pytest.fixture(scope="session")
def fill_players():
    """Fill the database with dummy players."""
    team_list = list(alternative_team_names.keys())
    season = CURRENT_SEASON
    gameweek = 1
    with session_scope() as ts:
        if len(ts.scalars(select(Player)).all()) > 0:
            return
        for i, n in enumerate(dummy_players):
            p = Player()
            p.player_id = i
            p.fpl_api_id = i
            p.name = n
            logger.debug("Filling %d %s", i, n)
            try:
                ts.add(p)
            except Exception:
                logger.exception("Error adding %d %s", i, n)
            if i % 15 < 2:
                pos = "GKP"
            elif i % 15 < 7:
                pos = "DEF"
            elif i % 15 < 12:
                pos = "MID"
            else:
                pos = "FWD"
            team = team_list[i % 20]
            # make the first 15 players affordable,
            # the next 15 almost affordable,
            # the next 15 mostly unaffordable,
            # and rest very expensive
            price = value_generator(i // 15, pos)
            pa = PlayerAttributes()
            pa.season = season
            pa.team = team
            pa.gameweek = gameweek
            pa.price = price
            pa.position = pos
            player = ts.scalars(
                select(Player).where(Player.player_id == i).limit(1)
            ).first()
            pa.player = player
            ts.add(pa)
        ts.commit()
