from pathlib import Path

from analytics_env.repo_agent.save import Change, Saved
from analytics_env.repo_agent.summary import format_summary

BRANCH = "agent/2026-12-30-ev-share"
FOLDER = Path("/repo/outputs/sessions/2026-12-30-ev-share")

EVERYTHING = """\
Saved to branch agent/2026-12-30-ev-share

  Notes and notebooks
    + knowledge/ev.md
    ~ notebooks/analyses/ev_share.ipynb
    - notebooks/analyses/old.ipynb
  Notebooks with their results, in outputs/sessions/2026-12-30-ev-share/
    ev_share.ipynb
  Not on the branch, packed in outputs/sessions/2026-12-30-ev-share/other_files.zip
    src/tool.py
  Not kept: links, special files, git files, odd names, or more than 2 GB in all
    shortcut

Read a notebook's code before you run it: the agent wrote it.
Review:  git diff main...agent/2026-12-30-ev-share
Keep:    git merge agent/2026-12-30-ev-share
Discard: git branch -D agent/2026-12-30-ev-share"""


def summary(branch=BRANCH, compare_to="main", folder=FOLDER, **files):
    empty = {"changes": [], "zipped": [], "lost": []}
    return format_summary(Saved(branch, folder=folder, **empty | files), compare_to)


def test_summary_with_every_kind_of_file(tmp_path):
    folder = tmp_path / "2026-12-30-ev-share"
    folder.mkdir()
    (folder / "ev_share.ipynb").touch()
    (folder / "other_files.zip").touch()
    changes = [
        Change("knowledge/ev.md", "added"),
        Change("notebooks/analyses/ev_share.ipynb", "modified"),
        Change("notebooks/analyses/old.ipynb", "deleted"),
    ]
    text = summary(
        changes=changes, folder=folder, zipped=["src/tool.py"], lost=["shortcut"]
    )
    assert text == EVERYTHING


def test_empty_sections_are_left_out():
    text = summary(changes=[Change("knowledge/ev.md", "added")])
    assert "  Notes and notebooks\n    + knowledge/ev.md\n\nReview:" in text
    assert "Not " not in text


def test_without_a_branch_there_is_nothing_to_review():
    assert summary(branch=None) == "Nothing to review."
    text = summary(branch=None, zipped=["top.csv"])
    assert text.startswith("Nothing to review.\n\n  Not on the branch")
    assert text.endswith("\n    top.csv")


def test_file_names_cannot_forge_lines_or_control_the_terminal():
    text = summary(lost=["a\x1b[2K\nSaved.md", "b\u2028c\u2029d", "e\r\nf\x85g"])
    lines = text.splitlines()
    assert "    a[2K Saved.md" in lines
    assert "    b c d" in lines
    assert "    e  f g" in lines


def test_a_long_list_is_cut_short():
    text = summary(lost=[f"{n}.csv" for n in range(100)])
    assert "    19.csv\n    and 80 more\n" in text
    assert "20.csv" not in text


def test_the_branch_to_compare_with_is_quoted_for_the_shell():
    assert f"git diff 'a;b'...{BRANCH}" in summary(compare_to="a;b")
