"""
`game/` only imports the standard library and its own modules.

The layers contract in pyproject.toml checks that it doesn't import other airsenal
packages. This also checks for third-party libraries.

`game/` is only for the rules of FPL, so anything that needs a logger or a dataframe
belongs somewhere else.
"""

import ast
import sys
from pathlib import Path

import pytest

GAME = Path(__file__).resolve().parents[2] / "src" / "airsenal" / "game"


def game_modules() -> list[Path]:
    return sorted(GAME.glob("*.py"))


def imported_roots(tree: ast.AST):
    """The top-level package name of every import in the module."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, alias.name.split(".")[0]
        # relative imports are from the same package, which is allowed
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module, node.module.split(".")[0]


@pytest.mark.parametrize("path", game_modules(), ids=lambda p: p.name)
def test_imports_only_the_standard_library_or_a_sibling(path):
    offenders = [
        f"{path.name}: {module}"
        for module, root in imported_roots(ast.parse(path.read_text()))
        if root not in sys.stdlib_module_names
        and not module.startswith("airsenal.game.")
    ]
    assert not offenders, (
        "game/ must import only the standard library and its own modules:\n"
        + "\n".join(offenders)
    )


def test_there_is_something_to_check():
    """The tests above would always pass if no files were found."""
    assert {p.name for p in game_modules()} >= {
        "enums.py",
        "mappings.py",
        "scoring.py",
        "season.py",
    }
