"""What the user sees when a session ends."""

import re
import shlex

from analytics_env.repo_agent.save import OTHER_FILES, Saved
from analytics_env.repo_agent.session import clean

_MARKS = {"added": "+", "modified": "~", "deleted": "-"}
_LONGEST_LIST = 20
# Everything str.splitlines() breaks at.
_LINE_BREAK = re.compile("[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]")


def format_summary(saved: Saved, compare_to: str) -> str:
    """Say where the session's files went, and how to review, keep or discard them."""
    changes = [f"{_MARKS[change.kind]} {change.path}" for change in saved.changes]
    lines = _section("Notes and notebooks", changes)
    if saved.folder:
        folder = f"outputs/sessions/{saved.folder.name}/"
        names = sorted(path.name for path in saved.folder.glob("*.ipynb"))
        lines += _section(f"Notebooks with their results, in {folder}", names)
        heading = f"Not on the branch, packed in {folder}{OTHER_FILES}"
        lines += _section(heading, saved.zipped)
    heading = (
        "Not kept: links, special files, git files, odd names, or more than 2 GB in all"
    )
    lines += _section(heading, saved.lost)
    if lines:
        lines.insert(0, "")

    if saved.branch is None:
        return "\n".join(["Nothing to review.", *lines])
    lines.append("")
    if any(c.path.endswith(".ipynb") and c.kind != "deleted" for c in saved.changes):
        lines.append("Read a notebook's code before you run it: the agent wrote it.")
    return "\n".join(
        [
            f"Saved to branch {saved.branch}",
            *lines,
            f"Review:  git diff {shlex.quote(compare_to)}...{saved.branch}",
            f"Keep:    git merge {saved.branch}",
            f"Discard: git branch -D {saved.branch}",
        ]
    )


def _section(heading: str, files: list[str]) -> list[str]:
    if not files:
        return []
    # The agent chose the names, so make each one safe to print on a line of its own.
    shown = [clean(_LINE_BREAK.sub(" ", file)) for file in files[:_LONGEST_LIST]]
    if len(files) > _LONGEST_LIST:
        shown.append(f"and {len(files) - _LONGEST_LIST} more")
    return [f"  {heading}", *(f"    {line}" for line in shown)]
