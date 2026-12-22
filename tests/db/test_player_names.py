"""
Finding a player whose name is spelled differently in the database.

Names can be different in Transfermarkt, the FPL API and the packaged season files. If
there is no exact match for an absence, the words in the name are compared instead,
ignoring accents and case.
"""

import itertools
from contextlib import contextmanager

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from airsenal.core.caching import clear_query_caches
from airsenal.db.models import Base, Player, PlayerMapping
from airsenal.db.queries.players import (
    fold_name,
    get_player,
    get_player_by_similar_name,
    name_tokens,
)


@contextmanager
def _session(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path}/names.db")
    Base.metadata.create_all(engine)
    dbsession = sessionmaker(bind=engine)()
    try:
        yield dbsession
    finally:
        dbsession.close()


@pytest.fixture
def named(tmp_path):
    """A database with players that have the names given by the test."""
    # The names are cached (see core/caching.py), so may be from another test's
    # database.
    clear_query_caches()
    with _session(tmp_path) as dbsession:
        next_id = itertools.count(1)

        def add(*names):
            player_id = next(next_id)
            player = Player()
            player.player_id = player_id
            player.name = names[0]
            player.display_name = names[1] if len(names) > 1 else None
            dbsession.add(player)
            for alt_name in names[2:]:
                mapping = PlayerMapping()
                mapping.player_id = player_id
                mapping.alt_name = alt_name
                dbsession.add(mapping)
            dbsession.commit()
            return player

        yield dbsession, add
    clear_query_caches()


@pytest.mark.parametrize(
    ("written", "folded"),
    [
        ("Joško Gvardiol", "josko gvardiol"),
        ("Łukasz Fabiański", "lukasz fabianski"),
        ("Albert Grønbæk", "albert gronbaek"),
        ("Takai Kōta", "takai kota"),
    ],
)
def test_fold_name_removes_accents_and_case(written, folded):
    assert fold_name(written) == folded


def test_name_tokens_splits_on_punctuation():
    """Names are split into words at hyphens and apostrophes."""
    assert name_tokens("Mark O\u2019Mahony") == {"mark", "o", "mahony"}
    assert name_tokens("Jamie Bynoe-Gittens") == {"jamie", "bynoe", "gittens"}


@pytest.mark.parametrize(
    ("on_file", "asked_for", "why"),
    [
        ("Joško Gvardiol", "Josko Gvardiol", "the accents are dropped"),
        ("Tanaka Ao", "Ao Tanaka", "the names are the other way round"),
        (
            "Matheus Santos Carneiro da Cunha",
            "Matheus Cunha",
            "the family names in the middle are dropped",
        ),
        ("Daniel Ballard", "Dan Ballard", "the given name is shortened"),
        ("Hannibal Mejbri", "Hannibal", "only the name he plays under is given"),
        (
            "Mark O\u2019Mahony",
            "Mark O'Mahony",
            "the apostrophe is a curly one on one side",
        ),
    ],
)
def test_finds_player_with_different_spelling(named, on_file, asked_for, why):
    dbsession, add = named
    player = add(on_file)

    assert get_player(asked_for, dbsession=dbsession) is None, "not an exact match"
    assert get_player_by_similar_name(asked_for, dbsession=dbsession) is player, why


def test_closest_match_is_used(named):
    """Both match "Rodrigo Gomes", but one of them has an extra word."""
    dbsession, add = named
    add("Rodrigo Martins Gomes")
    add("Rodrigo Gomes Ferreira da Silva")

    assert get_player_by_similar_name("Rodrigo Gomes", dbsession=dbsession).name == (
        "Rodrigo Martins Gomes"
    )


def test_ambiguous_name_has_no_match(named):
    """Guessing could give a player someone else's absence."""
    dbsession, add = named
    add("Danny Ward")
    add("Daniel Ward")

    assert get_player_by_similar_name("Dan Ward", dbsession=dbsession) is None


def test_short_first_name_does_not_match_longer_name(named):
    """Otherwise "Jo" would match every name starting with Jo."""
    dbsession, add = named
    add("Joseph Willock")

    assert get_player_by_similar_name("Jo Willock", dbsession=dbsession) is None


def test_surname_alone_does_not_match(named):
    """All the words must match, not just the surname."""
    dbsession, add = named
    add("Kieffer Moore")

    assert get_player_by_similar_name("Kobei Moore", dbsession=dbsession) is None


def test_display_and_alternative_names_are_searched(named):
    dbsession, add = named
    player = add("Carlos Henrique Casimiro", "Casemiro", "Casemiro da Silva")

    assert get_player_by_similar_name("Casemiro", dbsession=dbsession) is player
