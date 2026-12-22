import pytest

from airsenal.game.mappings import alternative_team_names, canonical_team_name


@pytest.mark.parametrize(
    ("name", "code"),
    [
        ("ARS", "ARS"),
        ("Arsenal FC", "ARS"),
        ("1", "ARS"),
        ("Spurs", "TOT"),
        ("Brighton & Hove Albion", "BHA"),
    ],
)
def test_canonical_team_name(name, code):
    assert canonical_team_name(name) == code


def test_canonical_team_name_unknown_team():
    assert canonical_team_name("Real Madrid") is None


def test_team_aliases_are_unique():
    """Otherwise an alias could give the wrong team."""
    names = [*alternative_team_names]
    names += [alias for aliases in alternative_team_names.values() for alias in aliases]
    assert len(names) == len(set(names))
