"""The analyst's guide and notes, kept as Markdown files in ``knowledge/``."""

from pathlib import Path

_GUIDE = "guide.md"


def load_knowledge(folder: Path) -> str:
    """Join the guide and then the notes, each under a line with its file name."""
    files = sorted(folder.glob("*.md"), key=lambda p: (p.name != _GUIDE, p.name))
    return "\n\n".join(
        f"# {path.name}\n\n{path.read_text(encoding='utf-8').strip()}" for path in files
    )
