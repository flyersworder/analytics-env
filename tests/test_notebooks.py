"""Validate that all Jupyter notebooks in notebooks/ are well-formed and that
everything they import is installed (catches missing dependencies without
running the notebooks or calling any LLM)."""

import ast
import importlib.util
from pathlib import Path

import nbformat
import pytest
import yaml
from IPython.core.inputtransformer2 import TransformerManager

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
        # Let IPython rewrite magics (%x, %%sql, !cmd, x = !cmd, obj?) into
        # plain Python, exactly as the kernel would, before parsing.
        source = TransformerManager().transform_cell(cell.source)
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


def test_import_scan_handles_ipython_syntax():
    """Cell magics, shell escapes and help syntax must not break the scan."""
    nb = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_code_cell("%%sql\nSELECT * FROM tips"),
            nbformat.v4.new_code_cell("files = !ls\nimport json"),
            nbformat.v4.new_code_cell("%matplotlib inline\nfrom pathlib import Path"),
            nbformat.v4.new_code_cell("Path?"),
        ]
    )
    assert set(_top_level_imports(nb)) == {"json", "pathlib"}


def test_docs_leave_out_the_agents_notebooks():
    """`make docs` runs what it renders, and a notebook can ask to be executed."""
    config = yaml.safe_load((NOTEBOOKS_DIR / "_quarto.yml").read_text())
    render = config["project"]["render"]
    # Quarto ignores exclusions next to a bare "*", so the suffixes are listed.
    assert render == ["*.qmd", "*.ipynb", "*.md", "!/analyses/"]
