"""Tests for creating the player summary files from a season's FPL data."""

from airsenal.export.player_summary import opta_code


def test_opta_code_from_api():
    assert opta_code({"code": 1, "opta_code": "man2"}) == "man2"


def test_opta_code_from_code():
    """Before 24/25 there is no `opta_code`, but we can create it from `code`."""
    assert opta_code({"code": 451340}) == "p451340"
