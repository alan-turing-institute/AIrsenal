"""
Check that the imports in every notebook exist.

This checks every `from airsenal... import ...` in the notebooks. They are only for
exploring, so we don't run them or check anything else.
"""

import ast
import importlib
import json
from pathlib import Path

import pytest

NOTEBOOKS = sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*.ipynb"))


def airsenal_imports(path):
    """(module, name) for every `from airsenal... import name` in a notebook."""
    imports = []
    cells = json.loads(path.read_text())["cells"]
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        try:
            tree = ast.parse("".join(cell["source"]))
        except SyntaxError:
            # ignore cells that aren't valid Python, such as unfinished ones
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                "airsenal"
            ):
                imports.extend((node.module, alias.name) for alias in node.names)
    return imports


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_imports_resolve(path):
    missing = []
    for module_name, name in airsenal_imports(path):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            missing.append(f"{module_name} does not exist")
            continue
        if not hasattr(module, name):
            missing.append(f"{module_name} has no {name}")
    assert not missing, f"{path.name}:\n" + "\n".join(dict.fromkeys(missing))


def test_there_are_notebooks_to_check():
    """Without any notebooks, the test above wouldn't check anything."""
    assert NOTEBOOKS
