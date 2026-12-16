"""Execute every notebook top to bottom, with stand-in LLMs (see notebook_fakes).

Catches what parsing can't: renamed columns, broken chains, API changes in
pandas/DuckDB/LangChain, cells that depend on deleted ones. Needs network
access for the seaborn sample datasets. Skip with ``pytest -m "not notebooks"``.
"""

from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

NOTEBOOKS_DIR = Path("notebooks")
TESTS_DIR = Path(__file__).parent.resolve()

# Notebooks that need data that isn't in the repo.
NEEDS_PRIVATE_DATA = {"patent_analysis.ipynb"}

NOTEBOOKS = [
    p for p in sorted(NOTEBOOKS_DIR.glob("*.ipynb")) if p.name not in NEEDS_PRIVATE_DATA
]

SETUP_CELL = (
    "import sys\n"
    f"sys.path.insert(0, {str(TESTS_DIR)!r})\n"
    "import notebook_fakes\n"
    "notebook_fakes.install()"
)


@pytest.mark.notebooks
@pytest.mark.parametrize("notebook_path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_runs(notebook_path):
    nb = nbformat.read(notebook_path, as_version=4)
    nb.cells.insert(0, nbformat.v4.new_code_cell(SETUP_CELL))
    client = NotebookClient(
        nb,
        timeout=180,
        kernel_name="python3",
        resources={"metadata": {"path": str(NOTEBOOKS_DIR)}},
    )
    client.execute()  # raises CellExecutionError with the failing cell's traceback
