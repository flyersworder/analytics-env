"""Validate that all Jupyter notebooks in notebooks/ are well-formed and that
everything they import is installed (catches missing dependencies without
running the notebooks or calling any LLM)."""

import ast
import importlib.util
from pathlib import Path

import nbformat
import pytest

NOTEBOOKS_DIR = Path("notebooks")
NOTEBOOKS = sorted(NOTEBOOKS_DIR.glob("*.ipynb"))


def _read(path):
    with open(path) as f:
        return nbformat.read(f, as_version=4)


def _top_level_imports(nb):
    """Yield top-level module names imported by the notebook's code cells."""
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        # Drop IPython magics and shell escapes, which aren't valid Python.
        source = "\n".join(
            line
            for line in cell.source.splitlines()
            if not line.lstrip().startswith(("%", "!"))
        )
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                yield from (alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                yield node.module.split(".")[0]


@pytest.mark.parametrize("notebook_path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_parses(notebook_path):
    """Each notebook should be valid nbformat v4."""
    nb = _read(notebook_path)
    assert nb.cells, f"{notebook_path.name} has no cells"


@pytest.mark.parametrize("notebook_path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_imports_are_installed(notebook_path):
    """Every module a notebook imports must be installed in this environment."""
    missing = sorted(
        {
            name
            for name in _top_level_imports(_read(notebook_path))
            if importlib.util.find_spec(name) is None
        }
    )
    assert not missing, f"{notebook_path.name} imports missing modules: {missing}"
