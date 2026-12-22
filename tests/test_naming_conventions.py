"""
Check the naming conventions in CodingConventions.md.

A gameweek is `gameweek`, a list of them is `gameweeks`, the number of something starts
with `n_`, such as `n_gameweeks`, and positions and chips use their enums. The code
would still run if these weren't followed, so we check them here.
"""

import ast
import re
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "airsenal"

# Position is a StrEnum, so strings also work and aren't found by the type checker.
# Two modules are allowed to use strings: game/enums.py, which defines the positions,
# and game/mappings.py, which has the names used by the FPL API (including "MID" for
# Middlesbrough).
POSITION_LITERALS = {"GKP", "DEF", "MID", "FWD"}
POSITION_LITERAL_EXEMPT = {"game/enums.py", "game/mappings.py"}

# Chip is also a StrEnum, and is defined in game/enums.py. The other modules allowed to
# use strings are game/mappings.py and apply/transfers.py, which have the names used by
# the FPL API, and export/db_dump.py, which has the Transaction table's column names.
CHIP_LITERALS = {"wildcard", "free_hit", "bench_boost", "triple_captain"}
CHIP_LITERAL_EXEMPT = {
    "game/enums.py",
    "game/mappings.py",
    "apply/transfers.py",
    "export/db_dump.py",
}

# banned name -> what to use instead
BANNED_PARAMETERS = {
    "gw_range": "gameweeks",
    "gameweek_range": "gameweeks",
    "weeks_ahead": "n_gameweeks",
    "num_gameweeks": "n_gameweeks",
    "gw_ahead": "n_gameweeks",
    "num_weeks": "n_gameweeks",
    "pred_tag": "prediction_tag",
    "num_match_to_use": "n_matches_to_use",
    "n_games_to_use": "n_matches_to_use",
    "apifetcher": "fetcher",
}


def squashed(name):
    """Remove separators, so different ways to write the same name are equal."""
    return name.lower().replace("_", "").replace("-", "")


# Other ways to write the same names are also banned, such as `weeks_ahead`,
# `WeeksAhead` and `--weeks-ahead`.
BANNED_SPELLINGS = {squashed(old): new for old, new in BANNED_PARAMETERS.items()}


def source_files():
    return sorted(SRC.rglob("*.py"))


def functions_in(path: Path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            yield node


def parameters_of(node):
    args = node.args
    for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs]:
        yield arg
    for arg in (args.vararg, args.kwarg):
        if arg is not None:
            yield arg


@pytest.mark.parametrize("path", source_files(), ids=lambda p: str(p.relative_to(SRC)))
def test_no_banned_parameter_names(path):
    offenders = [
        f"{path.relative_to(SRC)}:{arg.lineno} {node.name}({arg.arg}=...) "
        f"- use {BANNED_PARAMETERS[arg.arg]}"
        for node in functions_in(path)
        for arg in parameters_of(node)
        if arg.arg in BANNED_PARAMETERS
    ]
    assert not offenders, "\n".join(offenders)


# Gameweek is always written in full, such as `gameweek`, `n_gameweeks`,
# `gameweek_start` or `bench_boost_gameweek`. `week` is also not allowed, as we never
# use calendar weeks.
GAMEWEEK_ABBREVIATIONS = {"gw", "gws", "week", "weeks"}

# The number of something is always `n_`, such as `n_transfers` or `--n-threads`.
COUNT_WORDS = {"num", "nb", "number"}


def name_parts(name):
    """The words in a snake_case, CamelCase or --flag name."""
    parts = []
    for chunk in re.split(r"[-_]", name.lstrip("-")):
        parts += re.findall(r"[A-Z]+(?![a-z])|[A-Z][a-z]*|[a-z]+|\d+", chunk)
    return [part.lower() for part in parts]


def uses_other_count_word(name):
    return any(part in COUNT_WORDS for part in name_parts(name))


def abbreviates_gameweek(name):
    return any(part in GAMEWEEK_ABBREVIATIONS for part in name_parts(name))


def named_nodes(tree):
    """Every name defined in a module, and its command line options."""
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            yield node.name, node.lineno
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            yield node.id, node.lineno
        elif isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store):
            yield node.attr, node.lineno
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value.startswith("--")
        ):
            yield node.value, node.lineno


def names_and_parameters(path):
    """As `named_nodes`, and the parameters of every function."""
    yield from named_nodes(ast.parse(path.read_text()))
    for node in functions_in(path):
        for arg in parameters_of(node):
            yield arg.arg, arg.lineno


@pytest.mark.parametrize("path", source_files(), ids=lambda p: str(p.relative_to(SRC)))
def test_no_banned_names(path):
    """Banned names can't be used for anything, including types and options."""
    offenders = [
        f"{path.relative_to(SRC)}:{lineno} {name} "
        f"- use {BANNED_SPELLINGS[squashed(name)]}"
        for name, lineno in named_nodes(ast.parse(path.read_text()))
        if squashed(name) in BANNED_SPELLINGS
    ]
    assert not offenders, "\n".join(offenders)


@pytest.mark.parametrize("path", source_files(), ids=lambda p: str(p.relative_to(SRC)))
def test_counts_start_with_n(path):
    """No names include `num`, such as `num_transfers`. They use `n_transfers`."""
    offenders = [
        f"{path.relative_to(SRC)}:{lineno} {name} - use n_ for the number of something"
        for name, lineno in names_and_parameters(path)
        if uses_other_count_word(name)
    ]
    assert not offenders, "\n".join(offenders)


@pytest.mark.parametrize("path", source_files(), ids=lambda p: str(p.relative_to(SRC)))
def test_gameweek_is_not_abbreviated(path):
    """
    No names include `gw` or `week`.

    The other checks only look at whole names, so wouldn't find `next_gw`, for example.
    """
    offenders = [
        f"{path.relative_to(SRC)}:{lineno} {name} - a gameweek is spelled out"
        for name, lineno in names_and_parameters(path)
        if abbreviates_gameweek(name)
    ]
    assert not offenders, "\n".join(offenders)


@pytest.mark.parametrize("path", source_files(), ids=lambda p: str(p.relative_to(SRC)))
def test_gameweek_is_not_int_or_list(path):
    """A parameter called `gameweek` is one gameweek, never `int | list[int]`."""
    offenders = []
    for node in functions_in(path):
        for arg in parameters_of(node):
            if arg.arg != "gameweek" or arg.annotation is None:
                continue
            annotation = ast.unparse(arg.annotation)
            if "list" in annotation and "int" in annotation:
                offenders.append(
                    f"{path.relative_to(SRC)}:{arg.lineno} "
                    f"{node.name}(gameweek: {annotation}) - split into two parameters"
                )
    assert not offenders, "\n".join(offenders)


@pytest.mark.parametrize("path", source_files(), ids=lambda p: str(p.relative_to(SRC)))
def test_chips_use_enum(path):
    """`Chip.WILDCARD`, not `"wildcard"`."""
    relative = str(path.relative_to(SRC))
    if relative in CHIP_LITERAL_EXEMPT:
        pytest.skip(f"{relative} is the string boundary")
    offenders = [
        f'{relative}:{node.lineno} "{node.value}" - use Chip.{node.value.upper()}'
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Constant) and node.value in CHIP_LITERALS
    ]
    assert not offenders, "\n".join(offenders)


@pytest.mark.parametrize("path", source_files(), ids=lambda p: str(p.relative_to(SRC)))
def test_positions_use_enum(path):
    """`Position.GKP`, not `"GKP"`."""
    relative = str(path.relative_to(SRC))
    if relative in POSITION_LITERAL_EXEMPT:
        pytest.skip(f"{relative} is the string boundary")
    offenders = [
        f'{relative}:{node.lineno} "{node.value}" - use Position.{node.value}'
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Constant) and node.value in POSITION_LITERALS
    ]
    assert not offenders, "\n".join(offenders)
