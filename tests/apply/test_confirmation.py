"""
Changes are only sent to the FPL API if the user confirms them, or uses a flag.

Changes made by `apply/` can't be undone, so it's important that this works.
"""

import pytest

from airsenal.apply import lineup as lineup_module
from airsenal.apply import transfers as transfers_module
from airsenal.core.console import confirm
from airsenal.game.enums import Chip


@pytest.mark.parametrize("answer", ["y", "yes", "Y", "YES", " yes "])
def test_confirm_accepts_yes(monkeypatch, answer):
    monkeypatch.setattr("builtins.input", lambda _: answer)
    assert confirm("go?", default=False) is True


@pytest.mark.parametrize("answer", ["", "n", "no", "maybe", "Ye", "1"])
def test_confirm_treats_other_answers_as_no(monkeypatch, answer):
    """Any answer that isn't recognised is treated as a no."""
    monkeypatch.setattr("builtins.input", lambda _: answer)
    assert confirm("go?", default=False) is False


def test_confirm_empty_answer_uses_default(monkeypatch):
    """An empty answer is a yes if set as the default, as in `airsenal run`."""
    monkeypatch.setattr("builtins.input", lambda _: "")
    assert confirm("continue?") is True
    assert confirm("continue?", default=True) is True


def test_transfers_not_applied_without_confirmation(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "no")
    assert transfers_module.confirm_transfers(1) is False


def test_more_than_two_transfers_confirmed_twice(monkeypatch):
    """More than two transfers means a points hit unless a chip is played."""
    answers = iter(["yes", "no"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert transfers_module.confirm_transfers(3) is False

    answers = iter(["yes", "yes"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert transfers_module.confirm_transfers(3) is True


def test_two_transfers_confirmed_once(monkeypatch):
    asked = []

    def record(prompt):
        asked.append(prompt)
        return "yes"

    monkeypatch.setattr("builtins.input", record)
    assert transfers_module.confirm_transfers(2) is True
    assert len(asked) == 1


def test_lineup_not_applied_without_confirmation(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "")
    monkeypatch.setattr(lineup_module, "formation_table", lambda *a, **k: "")
    assert lineup_module.confirm_lineup(squad=None, gameweek=1, tag="t") is False


def test_missing_team_id_raises_without_prompting():
    """A missing team ID raises an error, rather than asking the user for one."""

    class NoTeamId:
        FPL_TEAM_ID = None

    with pytest.raises(ValueError, match="No FPL team ID"):
        transfers_module.build_init_priced_transfers(fetcher=NoTeamId())


@pytest.mark.parametrize("n_transfers", [1, 15])
def test_playing_chip_confirmed_twice(monkeypatch, n_transfers):
    """The user is told that a chip will be played, however many transfers it has."""
    asked = []

    def record(prompt):
        asked.append(prompt)
        return "yes" if len(asked) == 1 else "no"

    monkeypatch.setattr("builtins.input", record)
    assert transfers_module.confirm_transfers(n_transfers, Chip.FREE_HIT) is False
    assert "play your free hit" in asked[1]


def test_new_squad_confirmed_once(monkeypatch):
    """There is no points hit for transfers before an entry's first gameweek."""
    answers = iter(["yes"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert transfers_module.confirm_transfers(15, is_new_squad=True) is True
