"""Strip notebooks the way this repo's nbstripout hook does."""

import warnings

import nbformat
import nbstripout
from nbformat.validator import normalize

# What the nbstripout hook removes by default; it doesn't export the list.
_NOTEBOOK_KEYS = [
    "metadata.signature",
    "metadata.widgets",
    "cell.metadata.collapsed",
    "cell.metadata.ExecuteTime",
    "cell.metadata.execution",
    "cell.metadata.heading_collapsed",
    "cell.metadata.hidden",
    "cell.metadata.scrolled",
]


def strip_notebook(
    content: bytes, base: bytes | None = None
) -> tuple[bytes, bool] | None:
    """Strip a notebook as the nbstripout hook does, and tell if it lost anything.

    Attachments go too, except those that are also in `base`, an earlier version.
    Returns None for a notebook that can't be read.
    """
    known = _attachments(base) if base is not None else []
    try:
        notebook = nbformat.reader.reads(content.decode("utf-8"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, notebook = normalize(notebook)  # adds missing cell ids
        for index, cell in enumerate(_cells(notebook)):
            if "id" in cell:
                cell["id"] = str(index)  # as nbstripout does; new ids are no loss
        original = _serialise(notebook)
        nbstripout.strip_output(
            notebook,
            keep_output=False,
            keep_count=False,
            keep_id=False,
            extra_keys=_NOTEBOOK_KEYS,
        )
        for cell in _cells(notebook):
            attachments = cell.pop("attachments", {})
            if kept := {k: v for k, v in attachments.items() if (k, v) in known}:
                cell["attachments"] = kept
            # A cell's own metadata can tell nbstripout to keep its outputs.
            if "outputs" in cell:
                cell["outputs"] = []
        stripped = _serialise(notebook)
    except Exception:  # the agent wrote it, so anything can be wrong with it
        return None
    return stripped, stripped != original


def _cells(notebook: nbformat.NotebookNode) -> list[nbformat.NotebookNode]:
    sheets = [notebook, *notebook.get("worksheets", [])]  # sheets: before v4
    return [cell for sheet in sheets for cell in sheet.get("cells", [])]


def _attachments(content: bytes) -> list[tuple[str, dict]]:
    """List the name and data of every attachment in a notebook."""
    try:
        cells = _cells(nbformat.reader.reads(content.decode("utf-8")))
        return [item for cell in cells for item in cell.get("attachments", {}).items()]
    except Exception:  # the base version can be broken too
        return []


def _serialise(notebook: nbformat.NotebookNode) -> bytes:
    # nbformat.writes() would also log the agent's text for an invalid notebook.
    text = nbformat.versions[notebook.nbformat].writes_json(notebook)
    return (text.removesuffix("\n") + "\n").encode("utf-8")
