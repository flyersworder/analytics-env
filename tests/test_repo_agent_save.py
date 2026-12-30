import json
import os
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import pytest

from analytics_env.repo_agent import save
from analytics_env.repo_agent.save import Change, save_session
from analytics_env.repo_agent.session import Session
from analytics_env.repo_agent.workcopy import base_files, export_copy, git, head

ANALYSIS = "notebooks/analyses/ev.ipynb"
RESULT = {
    "data": {"text/plain": ["OUTPUT-ROWS"]},
    "execution_count": 7,
    "metadata": {},
    "output_type": "execute_result",
}


def code_cell(executed=False, source="1 + 1"):
    return {
        "cell_type": "code",
        "execution_count": 7 if executed else None,
        "id": "c0ffee" if executed else "0",
        "metadata": {"execution": {"iopub.status.busy": "now"}} if executed else {},
        "outputs": [RESULT] if executed else [],
        "source": [source],
    }


def markdown_cell(**attachments):
    images = {name: {"image/png": data} for name, data in attachments.items()}
    return {
        "attachments": images,
        "cell_type": "markdown",
        "id": "0",
        "metadata": {},
        "source": ["Text"],
    }


def notebook(*cells, indent=1):
    """A notebook as text; with this indent, the way nbstripout writes one."""
    content = {"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    return json.dumps(content, indent=indent, sort_keys=True, ensure_ascii=False) + "\n"


def start_session(repo):
    session = Session(
        folder=repo / ".agent" / "one",
        base=head(repo),
        started=datetime(2026, 12, 30, 14, 30),
    )
    export_copy(repo, session.base, session.copy)
    session.write()
    return session


@pytest.fixture
def session(repo):
    return start_session(repo)


def write(session, path, content):
    target = session.copy / path
    target.parent.mkdir(parents=True, exist_ok=True)
    data = content if isinstance(content, bytes) else content.encode()
    target.write_bytes(data)
    return target


def on_branch(repo, saved, path):
    return git(repo, "show", f"{saved.branch}:{path}").decode()


def zipped(saved):
    """The files kept off the branch, by name."""
    with zipfile.ZipFile(saved.folder / "other_files.zip") as archive:
        return {name: archive.read(name).decode() for name in archive.namelist()}


def agent_branches(repo):
    return git(repo, "for-each-ref", "refs/heads/agent").decode()


def output_folders(repo):
    sessions = repo / "outputs/sessions"
    return sorted(p.name for p in sessions.iterdir()) if sessions.exists() else []


def user_state(repo):
    ours = (".git", ".agent", "outputs")
    files = [p for p in repo.rglob("*") if p.relative_to(repo).parts[0] not in ours]
    return (
        git(repo, "--no-optional-locks", "status", "--porcelain"),
        git(repo, "rev-parse", "HEAD", "main"),
        git(repo, "symbolic-ref", "HEAD"),
        (repo / ".git/index").read_bytes(),
        {p: p.read_bytes() for p in files if p.is_file()},
    )


@pytest.fixture(autouse=True)
def checkout_is_untouched(repo, session):
    before = user_state(repo)
    yield
    # A test may commit setup files of its own; it then checks from there.
    assert user_state(repo) == getattr(session, "user_state", before)


@pytest.fixture
def restart(repo, session):
    """Commit more files and start the session from there."""

    def _restart(files):
        for path, content in files.items():
            (repo / path).parent.mkdir(parents=True, exist_ok=True)
            (repo / path).write_text(content, encoding="utf-8")
        git(repo, "add", "--force", *files)
        git(repo, "commit", "-m", "more files")
        shutil.rmtree(session.folder)
        session.base = start_session(repo).base
        session.user_state = user_state(repo)
        return session

    return _restart


# --- What reaches the branch


def test_notes_and_notebooks_become_one_commit_on_a_named_branch(
    repo, session, restart
):
    restart({"knowledge/old.md": "old", "knowledge/wrong.md": "22%"})
    session.title, session.summary = "EV share", "Found X."
    write(session, "knowledge/ev.md", "2024 is incomplete")
    write(session, "knowledge/wrong.md", "11.7%")
    write(session, "notebooks/analyses/ev_share.ipynb", notebook(code_cell()))
    (session.copy / "knowledge/old.md").unlink()
    saved = save_session(repo, session)
    assert saved.branch == "agent/2026-12-30-ev-share"
    assert saved.changes == [
        Change("knowledge/ev.md", "added"),
        Change("knowledge/old.md", "deleted"),
        Change("knowledge/wrong.md", "modified"),
        Change("notebooks/analyses/ev_share.ipynb", "added"),
    ]
    log = git(repo, "log", "-1", "--format=%s|%b|%P", saved.branch).decode().strip()
    assert log == f"EV share|Found X.\n|{session.base}"
    assert on_branch(repo, saved, "knowledge/wrong.md") == "11.7%"
    before, after = base_files(repo, session.base), base_files(repo, saved.branch)
    changed = {path for path, _ in before.items() ^ after.items()}
    assert changed == {change.path for change in saved.changes}
    assert (saved.folder, saved.zipped, saved.lost) == (None, [], [])
    assert not session.folder.exists()


def test_no_changes_means_no_branch(repo, session):
    saved = save_session(repo, session)
    assert (saved.branch, saved.changes) == (None, [])
    assert (saved.folder, saved.zipped, saved.lost) == (None, [], [])
    assert agent_branches(repo) == ""
    assert output_folders(repo) == []
    assert not session.folder.exists()


def test_a_session_without_a_title_is_named_after_its_first_file(repo, session):
    write(session, "knowledge/ev_patents.md", "x")
    assert save_session(repo, session).branch == "agent/2026-12-30-ev-patents"


@pytest.mark.parametrize(
    ("title", "summary", "message"),
    [
        ("EV\nshare\x1b[2K", "Two\nlines\x07", "EV share[2K\n\nTwo\nlines\n"),
        ("\x07", "", "Agent session\n"),
    ],
)
def test_commit_message(repo, session, title, summary, message):
    session.title, session.summary = title, summary
    write(session, "knowledge/ev.md", "x")
    saved = save_session(repo, session)
    assert git(repo, "log", "-1", "--format=%B", saved.branch).decode() == message + (
        "\n"
    )


def test_names_of_branches_and_output_folders_are_not_reused(repo, session):
    session.title = "EV share"
    git(repo, "branch", "agent/2026-12-30-ev-share")
    (repo / "outputs/sessions/2026-12-30-ev-share-2").mkdir(parents=True)
    write(session, "knowledge/ev.md", "x")
    assert save_session(repo, session).branch == "agent/2026-12-30-ev-share-3"


def test_repos_with_sha256_ids_work(repo, session):
    shutil.rmtree(repo / ".git")
    git(repo, "init", "--object-format=sha256", "--initial-branch=main")
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "user.email", "test@example.com")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "initial")
    shutil.rmtree(session.folder)
    session.base = start_session(repo).base
    session.user_state = user_state(repo)
    write(session, "knowledge/ev.md", "x")
    assert save_session(repo, session).changes == [Change("knowledge/ev.md", "added")]


# --- What stays off it


@pytest.mark.parametrize(
    "path",
    [
        "src/tool.py",
        "README.md",
        "notebooks/old.ipynb",  # `make test` runs these
        "notebooks/new.ipynb",
        "notebooks/analyses/conftest.py",
        "notebooks/analyses/chart.png",
        "notebooks/analyses/deep/a.ipynb",
        "knowledge/top.csv",
        "knowledge/a.ipynb",
        "knowledge/deep/a.md",
        "knowledge/.hidden.md",
        "knowledge/two words.md",
        "knowledge/größe.md",
        # Coding agents load these by name.
        "knowledge/AGENTS.md",
        "knowledge/AGENTS.override.md",
        "knowledge/claude.md",
        "knowledge/GEMINI.md",
        "knowledge/skill.md",
        "Knowledge/a.md",  # another folder than knowledge/ on Linux and in git
        ".envrc",
    ],
)
def test_anything_else_is_zipped_instead(repo, session, path):
    if path == "Knowledge/a.md" and (session.copy / "KNOWLEDGE").exists():
        pytest.skip("this disk ignores letter case")
    write(session, path, "changed")
    write(session, "knowledge/ev.md", "x")
    saved = save_session(repo, session)
    assert saved.changes == [Change("knowledge/ev.md", "added")]
    assert (saved.zipped, saved.lost) == ([path], [])
    assert zipped(saved) == {path: "changed"}
    assert not session.folder.exists()


def test_other_files_alone_make_no_branch(repo, session):
    write(session, "top.csv", "a,1")
    saved = save_session(repo, session)
    assert (saved.branch, saved.zipped) == (None, ["top.csv"])
    assert zipped(saved) == {"top.csv": "a,1"}


def test_a_planted_git_repo_is_harmless_once_unpacked(repo, session, tmp_path):
    marker = tmp_path / "ran"
    for folder in (".git", "charts"):  # git also takes the second for a repo
        for path in ("objects/x", "refs/x"):
            write(session, f"{folder}/{path}", "")
        write(session, f"{folder}/HEAD", "ref: refs/heads/main\n")
        config = f'[core]\nfsmonitor = "touch {marker};"\nworktree = .\n'
        write(session, f"{folder}/config", config)
    # The setup works: without the save step, git would run the command.
    subprocess.run(
        ["git", "status"], check=False, cwd=session.copy, capture_output=True
    )
    assert marker.exists()
    marker.unlink()

    saved = save_session(repo, session)
    in_git = [".git/HEAD", ".git/config", ".git/objects/x", ".git/refs/x"]
    assert saved.lost == [*in_git, "charts/HEAD"]
    assert not session.folder.exists()
    unpacked = tmp_path / "unpacked"
    with zipfile.ZipFile(saved.folder / "other_files.zip") as archive:
        archive.extractall(unpacked)
    for folder in (unpacked, unpacked / "charts"):
        subprocess.run(["git", "status"], check=False, cwd=folder, capture_output=True)
    assert not marker.exists()


def test_unpacking_over_the_repo_leaves_its_git_folder_alone(repo, session):
    write(session, "src/tool.py", "changed")  # a reason to unpack it there
    write(session, ".git/config", "planted")
    write(session, "sub/.GIT/hooks/pre-commit", "planted")
    saved = save_session(repo, session)
    assert zipped(saved) == {"src/tool.py": "changed"}
    assert saved.lost == [".git/config", "sub/.GIT/hooks/pre-commit"]


def test_large_files_are_zipped_and_none_is_lost(repo, session, restart):
    big = "x" * (26 * 1024 * 1024)
    restart({"same.txt": big, "changed.txt": big})
    write(session, "changed.txt", "y" + big[1:])  # of the same size
    write(session, "result.parquet", big)
    write(session, ANALYSIS, big)
    saved = save_session(repo, session)
    assert saved.zipped == ["changed.txt", ANALYSIS, "result.parquet"]
    assert saved.lost == []
    assert zipped(saved)["changed.txt"] == "y" + big[1:]


@pytest.mark.parametrize(
    "name",
    ["HEAD;1", "HEAD\x01", "a\\HEAD", "HEAD\n", "a\x1b.csv", os.fsdecode(b"\xff.csv")],
)
def test_names_that_unzip_would_change_are_not_packed(repo, session, name):
    try:
        write(session, f"charts/{name}", "x")
    except OSError:
        pytest.skip("this disk doesn't allow the name")
    saved = save_session(repo, session)
    assert (saved.zipped, saved.lost) == ([], [f"charts/{name}"])


def test_logs_and_caches_are_not_worth_a_mention(repo, session):
    for folder in (".pydantic-ai-harness/shell", "src/__pycache__", ".ruff_cache"):
        write(session, f"{folder}/x", "x")
    write(session, "notebooks/analyses/.ipynb_checkpoints/a.ipynb", "x")
    saved = save_session(repo, session)
    assert (saved.zipped, saved.lost, saved.folder) == ([], [], None)
    assert not session.folder.exists()


def test_ignored_notes_stay_off_the_branch(repo, session, restart):
    restart({".gitignore": "outputs/\n.agent/\ndata/\n.env\nknowledge/private*\n"})
    write(session, ".gitignore", "")  # the agent's own rules don't count
    write(session, "knowledge/private_notes.md", "secret")
    saved = save_session(repo, session)
    assert saved.changes == []
    assert saved.zipped == [".gitignore", "knowledge/private_notes.md"]


@pytest.mark.parametrize("content", [b"\xff\xfe", b"a\0b", b"x" * (512 * 1024 + 1)])
def test_notes_must_be_text_of_a_sensible_size(repo, session, restart, content):
    restart({"knowledge/ev.md": "good"})
    write(session, "knowledge/ev.md", content)
    saved = save_session(repo, session)
    assert (saved.changes, saved.zipped) == ([], ["knowledge/ev.md"])


# --- Hostile copies


@pytest.fixture
def secret(tmp_path):
    folder = tmp_path / "private"
    folder.mkdir()
    (folder / "ev.md").write_text("SECRET", encoding="utf-8")
    return folder


def test_a_linked_file_is_not_followed(repo, session, secret):
    (session.copy / "knowledge/ev.md").symlink_to(secret / "ev.md")
    (session.copy / "shortcut").symlink_to(secret)
    saved = save_session(repo, session)
    assert saved.changes == []
    assert saved.lost == ["knowledge/ev.md", "shortcut"]
    assert saved.folder is None
    assert (secret / "ev.md").read_text() == "SECRET"


@pytest.mark.parametrize("folder", ["knowledge", "notebooks", "notebooks/analyses"])
def test_a_linked_folder_stops_the_save(repo, session, secret, folder):
    target = session.copy / folder
    if target.exists():
        shutil.rmtree(target)
    target.symlink_to(secret)
    with pytest.raises(OSError, match=Path(folder).name):
        save_session(repo, session)
    assert agent_branches(repo) == ""
    assert (session.folder / "session.json").exists()


def test_pipes_do_not_block(repo, session):
    os.mkfifo(session.copy / "knowledge/ev.md")
    os.mkfifo(session.copy / "pipe")
    saved = save_session(repo, session)
    assert (saved.changes, saved.lost) == ([], ["knowledge/ev.md", "pipe"])


def test_huge_files_are_not_read(repo, session):
    for path in ("knowledge/ev.md", "notebooks/analyses/a.ipynb", "src/tool.py"):
        with write(session, path, "").open("wb") as file:
            file.truncate(2**40)  # takes no space on the disk
    saved = save_session(repo, session)
    assert saved.changes == []
    assert saved.lost == [
        "knowledge/ev.md",
        "notebooks/analyses/a.ipynb",
        "src/tool.py",
    ]
    assert saved.folder is None


def test_a_committed_link_does_not_look_deleted(repo, session):
    # Links are never exported, so the copy doesn't have it.
    (repo / "knowledge/link.md").symlink_to("guide.md")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "link")
    shutil.rmtree(session.folder)
    session.base = start_session(repo).base
    session.user_state = user_state(repo)
    assert save_session(repo, session).changes == []


def test_a_missing_copy_stops_the_save(repo, session):
    shutil.rmtree(session.copy)
    with pytest.raises(FileNotFoundError):
        save_session(repo, session)
    assert agent_branches(repo) == ""


def test_a_folder_that_cannot_be_read_does_not_look_empty(repo, session):
    folder = session.copy / "knowledge"
    folder.chmod(0)
    try:
        with pytest.raises(PermissionError):
            save_session(repo, session)
    finally:
        folder.chmod(0o755)
    assert agent_branches(repo) == ""


def test_hooks_never_run(repo, session, tmp_path):
    marker = tmp_path / "ran"
    for name in ("pre-commit", "post-commit", "reference-transaction"):
        hook = repo / ".git/hooks" / name
        hook.parent.mkdir(exist_ok=True)
        hook.write_text(f"#!/bin/sh\ntouch '{marker}'\n", encoding="utf-8")
        hook.chmod(0o755)
    write(session, "knowledge/ev.md", "x")
    assert save_session(repo, session).branch
    assert not marker.exists()


# --- Notebooks


def test_the_branch_gets_no_outputs_and_the_user_gets_them_all(repo, session):
    session.title = "EV share"
    executed = notebook(code_cell(executed=True))
    write(session, ANALYSIS, executed)
    saved = save_session(repo, session)
    assert saved.changes == [Change(ANALYSIS, "added")]
    assert on_branch(repo, saved, ANALYSIS) == notebook(code_cell())
    assert saved.folder == repo / "outputs/sessions/2026-12-30-ev-share"
    assert [p.name for p in saved.folder.iterdir()] == ["ev.ipynb"]
    assert (saved.folder / "ev.ipynb").read_text() == executed
    assert not session.folder.exists()


def test_a_rerun_is_no_change_but_its_results_are_kept(repo, session, restart):
    restart({ANALYSIS: notebook(code_cell())})
    write(session, ANALYSIS, notebook(code_cell(executed=True)))
    saved = save_session(repo, session)
    assert (saved.branch, saved.changes) == (None, [])
    assert "OUTPUT-ROWS" in (saved.folder / "ev.ipynb").read_text()


def test_an_untouched_notebook_with_outputs_is_no_change(repo, session, restart):
    restart({ANALYSIS: notebook(code_cell(executed=True))})
    saved = save_session(repo, session)
    assert (saved.changes, saved.folder) == ([], None)


def test_images_embedded_earlier_stay(repo, session, restart):
    restart({ANALYSIS: notebook(markdown_cell(old="T0xE"))})
    write(session, ANALYSIS, notebook(markdown_cell(old="T0xE", new="TkVX")))
    saved = save_session(repo, session)
    assert saved.changes == []
    assert "TkVX" in (saved.folder / "ev.ipynb").read_text()


@pytest.mark.parametrize("marker", [{"keep_output": True}, {"tags": ["keep_output"]}])
def test_cells_cannot_ask_to_keep_their_outputs(repo, session, marker):
    cell = code_cell(executed=True)
    cell["metadata"] = marker
    write(session, ANALYSIS, notebook(cell))
    saved = save_session(repo, session)
    assert "OUTPUT-ROWS" not in on_branch(repo, saved, ANALYSIS)


@pytest.mark.parametrize("content", ["", "{", "[]", '{"nbformat": 99}', "[" * 100_000])
def test_a_broken_notebook_stays_off_the_branch(repo, session, content):
    write(session, ANALYSIS, content)
    saved = save_session(repo, session)
    assert (saved.changes, saved.zipped) == ([], [ANALYSIS])


def test_notebook_size_counts_after_stripping(repo, session):
    big = "x" * 600 * 1024
    cell = code_cell(executed=True)
    cell["outputs"] = [RESULT | {"data": {"text/plain": [big]}}]
    write(session, ANALYSIS, notebook(cell))
    write(session, "notebooks/analyses/big.ipynb", notebook(code_cell(source=big)))
    saved = save_session(repo, session)
    assert saved.changes == [Change(ANALYSIS, "added")]
    assert saved.zipped == ["notebooks/analyses/big.ipynb"]


def test_the_nbstripout_hook_has_nothing_left_to_do(repo, session, tmp_path):
    write(session, ANALYSIS, notebook(code_cell(executed=True)))
    saved = save_session(repo, session)
    target = tmp_path / "ev.ipynb"
    target.write_text(on_branch(repo, saved, ANALYSIS), encoding="utf-8")
    before = target.read_bytes()
    subprocess.run([sys.executable, "-m", "nbstripout", target], check=True)
    assert target.read_bytes() == before


# --- When saving fails


@pytest.mark.parametrize("error", [OSError("disk full"), KeyboardInterrupt()])
@pytest.mark.parametrize("command", ["read-tree", "commit-tree", "update-ref"])
def test_a_failed_save_loses_nothing(repo, session, monkeypatch, command, error):
    write(session, ANALYSIS, notebook(code_cell(executed=True)))

    def broken(repo, *args, **kwargs):
        if command in args:
            raise error
        return git(repo, *args, **kwargs)

    monkeypatch.setattr(save, "git", broken)
    with pytest.raises(type(error)):
        save_session(repo, session)
    assert agent_branches(repo) == ""
    assert output_folders(repo) == []
    assert (session.copy / ANALYSIS).exists()
    assert (session.folder / "session.json").exists()


def test_a_branch_made_meanwhile_is_not_overwritten(repo, session, monkeypatch):
    session.title = "EV share"
    write(session, "knowledge/ev.md", "x")

    def racing(repo, *args, **kwargs):
        if "update-ref" in args:
            git(repo, "branch", "agent/2026-12-30-ev-share", "main")
        return git(repo, *args, **kwargs)

    monkeypatch.setattr(save, "git", racing)
    with pytest.raises(RuntimeError, match="exists"):
        save_session(repo, session)
    assert git(repo, "rev-parse", "agent/2026-12-30-ev-share", "main").split()[0] == (
        session.base.encode()
    )
    assert session.copy.exists()
