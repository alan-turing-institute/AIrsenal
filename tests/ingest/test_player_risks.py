"""
Saving the gameweeks the FPL API says a player will miss.

The API only has current risks, so an update replaces the risks from the next gameweek
onwards. Past gameweeks use the daily history, or keep what they had without it.
"""

import pandas as pd
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from airsenal.db.models import Base, Player, PlayerRisk
from airsenal.ingest import player_risks as risks_module
from airsenal.ingest.player_risks import (
    fill_player_risks_for_past_season,
    fill_player_risks_from_api,
)

SEASON = "2627"
NEXT_GAMEWEEK = 10


def _risk(gameweek, prop="loan_ineligible"):
    return {"property": prop, "notes": f"Out in {gameweek}", "gameweek": gameweek}


class FakeFetcher:
    def __init__(self, risks_by_api_id):
        self._risks = risks_by_api_id

    def get_player_summary_data(self):
        return {api_id: {"scout_risks": risks} for api_id, risks in self._risks.items()}


@pytest.fixture
def dbsession(monkeypatch):
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine, autoflush=False)()
    for api_id in (101, 102):
        session.add(
            Player(
                player_id=api_id - 100,
                fpl_api_id=api_id,
                name=str(api_id),
                opta_code=f"p{api_id}",
            )
        )
    session.commit()
    monkeypatch.setattr(risks_module, "next_gameweek", lambda *a, **k: NEXT_GAMEWEEK)
    monkeypatch.setattr(risks_module, "load_risks_history", lambda _season: None)
    yield session
    session.close()


def _use_api(monkeypatch, risks_by_api_id):
    monkeypatch.setattr(
        risks_module, "get_fetcher", lambda: FakeFetcher(risks_by_api_id)
    )


def _use_history(monkeypatch, rows):
    """Each row is the day it was saved, the next gameweek, player and risk gameweek."""
    history = pd.DataFrame(
        [
            {
                "timestamp": pd.Timestamp(2026, 12, day),
                "gameweek": gameweek,
                "opta_code": f"p{api_id}",
                "player": "the name in FPL",
                "property": "loan_ineligible" if risk_gameweek else "suspension_risk",
                "risk_gameweek": risk_gameweek,
            }
            for day, gameweek, api_id, risk_gameweek in rows
        ]
    )
    monkeypatch.setattr(risks_module, "load_risks_history", lambda _season: history)


def _recorded(dbsession):
    return sorted(
        (row.player_id, row.gameweek, row.property)
        for row in dbsession.scalars(select(PlayerRisk))
    )


def test_risks_are_saved_for_each_player(dbsession, monkeypatch):
    _use_api(monkeypatch, {101: [_risk(12), _risk(30)], 102: [], 999: [_risk(15)]})
    fill_player_risks_from_api(SEASON, dbsession=dbsession)
    assert _recorded(dbsession) == [
        (1, 12, "loan_ineligible"),
        (1, 30, "loan_ineligible"),
    ]
    note = dbsession.scalars(select(PlayerRisk.notes)).first()
    assert note == "Out in 12"


def test_updating_twice_does_not_duplicate_risks(dbsession, monkeypatch):
    _use_api(monkeypatch, {101: [_risk(12)]})
    fill_player_risks_from_api(SEASON, dbsession=dbsession)
    fill_player_risks_from_api(SEASON, dbsession=dbsession)
    assert _recorded(dbsession) == [(1, 12, "loan_ineligible")]


def test_removed_risks_are_only_deleted_for_future_gameweeks(dbsession, monkeypatch):
    dbsession.add_all(
        [
            PlayerRisk(
                player_id=1, season=SEASON, gameweek=4, property="loan_ineligible"
            ),
            PlayerRisk(
                player_id=1, season=SEASON, gameweek=20, property="loan_ineligible"
            ),
        ]
    )
    dbsession.commit()
    _use_api(monkeypatch, {102: [_risk(NEXT_GAMEWEEK)]})
    fill_player_risks_from_api(SEASON, dbsession=dbsession)
    assert _recorded(dbsession) == [
        (1, 4, "loan_ineligible"),
        (2, NEXT_GAMEWEEK, "loan_ineligible"),
    ]


def test_last_risks_before_the_deadline_are_used(dbsession, monkeypatch):
    """The first match is moved from gameweek 8 to 9 the day before the deadline."""
    _use_history(
        monkeypatch,
        [
            (1, 8, 101, 8),
            (1, 8, 102, 8),
            (2, 8, 101, 9),
            (2, 8, 102, 8),
            (2, 8, 102, None),
            (5, 9, 101, 9),
            (5, 9, 101, 30),
        ],
    )
    fill_player_risks_for_past_season(SEASON, dbsession=dbsession, path="none")
    assert _recorded(dbsession) == [
        (1, 9, "loan_ineligible"),
        (2, 8, "loan_ineligible"),
    ]


def test_updating_corrects_past_gameweeks_from_the_history(dbsession, monkeypatch):
    """Gameweek 4 isn't in the history, and the API is used from the next gameweek."""
    dbsession.add_all(
        PlayerRisk(
            player_id=1, season=SEASON, gameweek=gameweek, property="loan_ineligible"
        )
        for gameweek in (4, 8)
    )
    dbsession.commit()
    _use_history(monkeypatch, [(1, 8, 102, 8), (5, NEXT_GAMEWEEK, 102, NEXT_GAMEWEEK)])
    _use_api(monkeypatch, {101: [_risk(NEXT_GAMEWEEK)]})
    for _ in range(2):
        fill_player_risks_from_api(SEASON, dbsession=dbsession)
    assert _recorded(dbsession) == [
        (1, 4, "loan_ineligible"),
        (1, NEXT_GAMEWEEK, "loan_ineligible"),
        (2, 8, "loan_ineligible"),
    ]


def test_history_replaces_loans_but_not_tournaments(dbsession, monkeypatch, tmp_path):
    path = tmp_path / "absences.csv"
    path.write_text(
        "details,from,until,days,reason,player\n"
        "Called up to national team,2026-12-15,2027-01-19,36,absence,101\n"
        "No eligibility,2026-10-17,2026-10-19,3,absence,102\n"
    )
    monkeypatch.setattr(
        risks_module,
        "resolve_absence_gameweeks",
        lambda row, _season, session: (
            session.get(Player, int(row["player"]) - 100),
            17,
            19,
        ),
    )
    _use_history(monkeypatch, [(23, 18, 101, 18)])
    fill_player_risks_for_past_season(SEASON, dbsession=dbsession, path=path)
    assert _recorded(dbsession) == [
        (1, 17, "international_duty"),
        (1, 18, "international_duty"),
        (1, 18, "loan_ineligible"),
        (2, 17, "loan_ineligible"),
    ]


def test_past_absences_known_in_advance(dbsession, monkeypatch, tmp_path):
    """Injuries, and players who weren't registered, are not included."""
    path = tmp_path / "absences.csv"
    path.write_text(
        "details,from,until,days,reason,player\n"
        "Called up to national team,2025-12-15,2026-01-19,36,absence,101\n"
        "No eligibility,2025-10-17,2025-10-19,3,absence,102\n"
        "No eligibility,2025-09-11,2025-12-31,112,absence,101\n"
        "Knee injury,2025-08-23,2025-09-13,22,injury,102\n"
    )

    def resolve(row, season, session):
        return session.get(Player, int(row["player"]) - 100), 17, 19

    monkeypatch.setattr(risks_module, "resolve_absence_gameweeks", resolve)

    for _ in range(2):  # filling it again doesn't duplicate them
        fill_player_risks_for_past_season("2526", dbsession=dbsession, path=path)

    assert _recorded(dbsession) == [
        (1, 17, "international_duty"),
        (1, 18, "international_duty"),
        (2, 17, "loan_ineligible"),
        (2, 18, "loan_ineligible"),
    ]
