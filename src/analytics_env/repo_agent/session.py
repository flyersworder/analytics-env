"""The on-disk record of a session, and safe forms of agent-written text."""

import json
import os
import re
import shutil
import unicodedata
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

_RECORD = "session.json"
_SLUG_LENGTH = 50


@dataclass
class Session:
    folder: Path
    base: str
    started: datetime
    title: str | None = None
    summary: str = ""

    @property
    def copy(self) -> Path:
        return self.folder / "copy"

    def write(self) -> None:
        # Kept beside the copy, not inside it, so the agent can't edit it.
        record = {
            "base": self.base,
            "started": self.started.isoformat(),
            "title": self.title,
            "summary": self.summary,
        }
        # Replaced in one step: an interrupted write must not lose the old record.
        scratch = self.folder / f"{_RECORD}.tmp"
        scratch.write_text(json.dumps(record), encoding="utf-8")
        os.replace(scratch, self.folder / _RECORD)

    @classmethod
    def read(cls, folder: Path) -> "Session":
        record = json.loads((folder / _RECORD).read_text(encoding="utf-8"))
        record["started"] = datetime.fromisoformat(record["started"])
        return cls(folder=folder, **record)

    def delete(self) -> None:
        # The record goes first: without it, a leftover folder isn't a session.
        (self.folder / _RECORD).unlink(missing_ok=True)
        shutil.rmtree(self.folder, ignore_errors=True)


def unsaved_sessions(folder: Path) -> list[Path]:
    """List the folders of sessions that were cut off before they were saved."""
    return [record.parent for record in sorted(folder.glob(f"*/{_RECORD}"))]


def clean(text: str) -> str:
    """Drop characters that can rewrite a terminal's output or fail to encode."""
    return "".join(
        c
        for c in text
        if c == "\n" or unicodedata.category(c) not in ("Cc", "Cf", "Cs")
    )


def branch_name(title: str | None, started: datetime, taken: set[str]) -> str:
    """Name a session's branch after its title, avoiding the names in `taken`."""
    ascii_title = (
        unicodedata.normalize("NFKD", title or "")
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_title.lower())[:_SLUG_LENGTH].strip("-")
    name = f"agent/{started:%Y-%m-%d}-{slug or f'{started:%H%M}'}"

    candidate, number = name, 1
    while candidate in taken:
        number += 1
        candidate = f"{name}-{number}"
    return candidate
