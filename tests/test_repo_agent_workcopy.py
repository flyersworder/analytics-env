import os

import pytest

from analytics_env.repo_agent.workcopy import (
    GitError,
    base_files,
    export_copy,
    git,
    head,
    repo_root,
    uncommitted,
    unmerged_branches,
)

TRACKED = {
    ".gitignore",
    "README.md",
    "src/tool.py",
    "notebooks/old.ipynb",
    "knowledge/guide.md",
}


def files_in(folder):
    return {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}


def commit_all(repo, message="change"):
    git(repo, "add", "-A")
    git(repo, "commit", "-m", message)


def test_git_failure_carries_stderr(repo):
    with pytest.raises(GitError, match="not-a-command"):
        git(repo, "not-a-command")


def test_git_failure_reports_stdout_when_stderr_is_empty(repo):
    with pytest.raises(GitError, match="nothing to commit"):
        git(repo, "commit", "-m", "empty")


def test_git_failure_without_output_names_only_the_subcommand(repo):
    with pytest.raises(GitError) as raised:
        git(repo, "-c", "a.b=c", "rev-parse", "--verify", "--quiet", "nope")
    assert str(raised.value) == "git rev-parse failed with exit code 1"


def test_git_ignores_inherited_repo_variables(repo, tmp_path, monkeypatch):
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.setenv(name, str(tmp_path / "elsewhere"))
    assert repo_root(repo) == repo
    assert set(git(repo, "ls-files").decode().split()) == TRACKED


def test_git_env_argument_can_set_the_index(repo, tmp_path):
    env = {"GIT_INDEX_FILE": str(tmp_path / "scratch-index")}
    assert git(repo, "ls-files", env=env) == b""


def test_copy_has_the_commit_and_nothing_else(repo, tmp_path):
    (repo / "README.md").write_text("uncommitted edit")
    export_copy(repo, head(repo), tmp_path / "copy")
    assert files_in(tmp_path / "copy") == TRACKED
    assert (tmp_path / "copy/README.md").read_text() == "hello\n"


def commit_with_folder(repo, folder):
    """Commit `<folder>/escaped.txt` without the checks of `git add`."""

    def output(*args, input=None):
        return git(repo, *args, input=input).decode().strip()

    blob = output("hash-object", "-w", "--stdin", input=b"escaped\n")
    inner = output("mktree", input=f"100644 blob {blob}\tescaped.txt\n".encode())
    outer = output("mktree", input=f"040000 tree {inner}\t{folder}\n".encode())
    return output("commit-tree", outer, "-m", "malformed")


@pytest.mark.parametrize(
    "folder",
    [
        "..",
        ".git",
        ".g\u200cit",  # HFS+ ignores the zero-width character
        "git~1",  # the NTFS short name of .git
    ],
)
def test_export_refuses_malformed_paths(repo, tmp_path, folder):
    commit = commit_with_folder(repo, folder)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    with pytest.raises(GitError, match="invalid path"):
        export_copy(repo, commit, scratch / "copy")
    assert list(scratch.iterdir()) == []


@pytest.mark.parametrize(
    "paths",
    [
        ("Notes.md", "notes.md"),
        ("Notes/a.md", "notes/b.md"),  # one folder, so one name would change
        ("Notes", "notes/a.md"),
    ],
)
def test_export_refuses_names_that_are_one_on_this_disk(repo, tmp_path, paths):
    blob = git(repo, "rev-parse", "HEAD:README.md").decode().strip()
    env = {"GIT_INDEX_FILE": str(tmp_path / "scratch-index")}
    for path in paths:
        entry = f"100644,{blob},{path}"
        git(repo, "update-index", "--add", "--cacheinfo", entry, env=env)
    tree = git(repo, "write-tree", env=env).decode().strip()
    commit = git(repo, "commit-tree", tree, "-m", "names").decode().strip()

    (tmp_path / "case").touch()
    if (tmp_path / "CASE").exists():
        with pytest.raises(GitError, match="(?i)notes"):
            export_copy(repo, commit, tmp_path / "copy")
        assert not (tmp_path / "copy").exists()
    else:
        export_copy(repo, commit, tmp_path / "copy")
        assert files_in(tmp_path / "copy") == set(paths)


def test_a_failed_export_leaves_no_partial_copy(repo, tmp_path, monkeypatch):
    def interrupted(_path, _content):
        raise KeyboardInterrupt

    monkeypatch.setattr("pathlib.Path.write_bytes", interrupted)
    with pytest.raises(KeyboardInterrupt):
        export_copy(repo, head(repo), tmp_path / "copy")
    assert not (tmp_path / "copy").exists()


def test_export_needs_a_new_folder(repo, tmp_path):
    (tmp_path / "copy").mkdir()
    (tmp_path / "copy/old.txt").write_text("old")
    with pytest.raises(FileExistsError):
        export_copy(repo, head(repo), tmp_path / "copy")
    assert files_in(tmp_path / "copy") == {"old.txt"}


def test_export_keeps_unusual_names_and_exact_bytes(repo, tmp_path):
    name = 'it\'s a "né".bin'
    content = b"a\r\nb\x00\n\n"
    (repo / name).write_bytes(content)
    # `git archive` would leave this file out.
    (repo / ".gitattributes").write_text("*.bin export-ignore\n")
    commit_all(repo)
    export_copy(repo, head(repo), tmp_path / "copy")
    assert (tmp_path / "copy" / name).read_bytes() == content


def test_export_keeps_the_executable_bit(repo, tmp_path):
    (repo / "run.sh").write_text("#!/bin/sh\n")
    (repo / "run.sh").chmod(0o755)
    commit_all(repo)
    export_copy(repo, head(repo), tmp_path / "copy")
    assert (tmp_path / "copy/run.sh").stat().st_mode & 0o111
    assert not (tmp_path / "copy/README.md").stat().st_mode & 0o111


def test_symlinks_and_submodules_are_listed_but_not_exported(repo, tmp_path):
    (repo / "link").symlink_to("README.md")
    git(repo, "add", "link")
    git(repo, "update-index", "--add", "--cacheinfo", f"160000,{head(repo)},sub")
    git(repo, "commit", "-m", "link and submodule")

    files = base_files(repo, head(repo))
    assert files["link"][0] == "120000"
    assert files["sub"][0] == "160000"
    export_copy(repo, head(repo), tmp_path / "copy")
    assert files_in(tmp_path / "copy") == TRACKED
    assert not (tmp_path / "copy/link").is_symlink()
    assert not (tmp_path / "copy/sub").exists()


def test_base_files_maps_paths_to_mode_and_blob(repo):
    files = base_files(repo, head(repo))
    assert set(files) == TRACKED
    mode, blob = files["README.md"]
    assert mode == "100644"
    assert git(repo, "cat-file", "blob", blob) == b"hello\n"


def test_uncommitted_lists_edits_and_new_files_but_not_ignored_ones(repo):
    (repo / "README.md").write_text("edit")
    (repo / "new file.txt").write_text("new")
    assert uncommitted(repo) == ["README.md", "new file.txt"]


def test_uncommitted_lists_staged_files_and_files_in_new_folders(repo):
    (repo / "src/tool.py").write_text("staged edit")
    git(repo, "add", "src/tool.py")
    (repo / "fresh/deeper").mkdir(parents=True)
    (repo / "fresh/a.txt").write_text("a")
    (repo / "fresh/deeper/b.txt").write_text("b")
    assert uncommitted(repo) == ["fresh/a.txt", "fresh/deeper/b.txt", "src/tool.py"]


def test_uncommitted_reports_both_paths_of_a_rename(repo):
    git(repo, "mv", "README.md", "ABOUT.md")
    assert uncommitted(repo) == ["ABOUT.md", "README.md"]


def test_the_index_is_left_alone(repo, tmp_path):
    # A changed timestamp makes a plain `git status` rewrite the index.
    os.utime(repo / "README.md", (0, 0))
    before = (repo / ".git/index").read_bytes()
    assert uncommitted(repo) == []
    export_copy(repo, head(repo), tmp_path / "copy")
    assert (repo / ".git/index").read_bytes() == before


def test_unmerged_branches(repo):
    for branch in ("agent/a", "other/c"):
        git(repo, "checkout", "-b", branch, "main")
        (repo / "README.md").write_text(branch)
        commit_all(repo)
    git(repo, "checkout", "main")
    git(repo, "branch", "agent/b")
    assert unmerged_branches(repo) == ["agent/a"]


def test_repo_root_from_a_subfolder(repo):
    assert repo_root(repo / "src") == repo


def test_head_when_detached(repo):
    commit = head(repo)
    git(repo, "checkout", "--detach")
    assert head(repo) == commit
    assert len(commit) == 40


@pytest.mark.usefixtures("git_isolation")
def test_no_commits_says_what_to_do(tmp_path):
    git(tmp_path, "init")
    with pytest.raises(GitError, match="Commit something first"):
        head(tmp_path)


def test_head_of_a_broken_branch_is_not_reported_as_no_commits(repo):
    (repo / ".git/refs/heads/main").write_text("1" * 40 + "\n")
    with pytest.raises(GitError) as raised:
        head(repo)
    assert "Commit something first" not in str(raised.value)


@pytest.mark.usefixtures("git_isolation")
def test_head_outside_a_repo_keeps_gits_message(tmp_path):
    with pytest.raises(GitError, match="not a git repository"):
        head(tmp_path)
