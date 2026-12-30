"""Turn a session's notes and notebooks into a git branch.

The agent wrote everything in the copy, so nothing from it runs, no link in it is
followed, and git never works inside it. Only plainly named files directly in the two
folders below can reach the branch; the rest is packed in a zip file.
"""

import hashlib
import io
import os
import re
import shutil
import stat
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Literal

from analytics_env.repo_agent.notebooks import strip_notebook
from analytics_env.repo_agent.session import Session, branch_name, clean
from analytics_env.repo_agent.workcopy import (
    FILE_MODES,
    SCRATCH_INDEX,
    GitError,
    base_files,
    git,
)

_NOTES = "knowledge"
_NOTEBOOKS = "notebooks/analyses"
# Coding agents load files with these names by themselves.
_SAVED = re.compile(
    rf"(?:{_NOTES}/(?!(?i:agents|claude|gemini|skill)\.)[A-Za-z0-9][A-Za-z0-9_-]*\.md"
    rf"|{_NOTEBOOKS}/[A-Za-z0-9][A-Za-z0-9_-]*\.ipynb)"
)
OTHER_FILES = "other_files.zip"
_MAX_SIZE = 512 * 1024
_MAX_READ = 25 * 1024 * 1024  # a notebook with its outputs
_MAX_ZIPPED = 2 * 1024**3  # in all; a file can claim any size without using the disk
# In a zip, no tool acts on a file by its name. The names must also be safe to unpack:
# unzip drops some characters, so that "HEAD;1" becomes "HEAD".
_SAFE_TO_UNPACK = re.compile(r"[\w .,()+=@#&'-]+")
# What tools leave behind; the first holds a log of every command the agent ran.
_UNREMARKABLE = {
    ".pydantic-ai-harness",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".ipynb_checkpoints",
}

# Path to (mode, blob id), as base_files() returns it.
type Files = dict[str, tuple[str, str]]


@dataclass(frozen=True)
class Change:
    path: str
    kind: Literal["added", "modified", "deleted"]


@dataclass(frozen=True)
class Saved:
    branch: str | None
    changes: list[Change]
    folder: Path | None  # with the notebooks that have outputs, and OTHER_FILES
    zipped: list[str]
    lost: list[str]


def save_session(repo: Path, session: Session) -> Saved:
    """Save a session's work and delete it; if this raises, it is still there to save."""
    base = base_files(repo, session.base)
    found = {
        **_read_folder(session.copy, _NOTES),
        **_read_folder(session.copy, _NOTEBOOKS),
    }
    # The user's own rules: they may keep some notes out of a public repo.
    ignored = _ignored(repo, list(found))
    files, results, others = {}, {}, []
    for path, content in found.items():
        old = base[path][1] if path in base else None
        if content is not None and old == _blob_id(
            io.BytesIO(content), len(content), len(session.base)
        ):
            continue
        for_branch = None if path in ignored else content
        if for_branch is not None and path.startswith(_NOTEBOOKS):
            before = git(repo, "cat-file", "blob", old) if old else None
            for_branch, lost_something = strip_notebook(content, before) or (None, None)
            if lost_something:
                results[path] = content
        if for_branch is None or not _is_text(for_branch):
            others.append(path)
            results.pop(path, None)
            continue
        store = ("hash-object", "-w", "--no-filters", "--stdin")
        blob = git(repo, *store, input=for_branch).decode().strip()
        if blob != old:
            files[path] = ("100644", blob)
    others += _changed_elsewhere(repo, session.copy, base, found.keys())
    zipped = _packable(session.copy, sorted(others))

    # Links were never in the copy, so they aren't missing from it.
    copied = {path for path, (mode, _) in base.items() if mode in FILE_MODES}
    deleted = {path for path in copied if _SAVED.fullmatch(path)} - found.keys()
    tree = _write_tree(repo, session.base, files, deleted)
    after = {path: entry for path, entry in base.items() if path not in deleted} | files
    if base_files(repo, tree) != after:
        raise RuntimeError("The new tree differs from the session's files.")
    changes = _changes(base, after)

    sessions = repo / "outputs" / "sessions"
    taken = _branches(repo)
    if sessions.exists():
        taken |= {f"agent/{folder.name}" for folder in sessions.iterdir()}
    title = session.title or (PurePosixPath(changes[0].path).stem if changes else None)
    branch = branch_name(title, session.started, taken)
    folder = sessions / branch.removeprefix("agent/") if results or zipped else None
    try:
        if folder:
            folder.mkdir(parents=True)
            for path, content in results.items():
                (folder / PurePosixPath(path).name).write_bytes(content)
        if zipped:
            _pack(session.copy, zipped, folder / OTHER_FILES)
        if changes:
            commit = _commit(repo, session, title, tree)
            # The empty old value makes this fail if the branch exists.
            git(repo, "update-ref", f"refs/heads/{branch}", commit, "")
    except BaseException:
        if folder:
            shutil.rmtree(folder, ignore_errors=True)
        raise

    session.delete()
    return Saved(
        branch=branch if changes else None,
        changes=changes,
        folder=folder,
        zipped=zipped,
        lost=sorted(set(others) - set(zipped)),
    )


# --- Reading the copy


def _read_folder(copy: Path, folder: str) -> dict[str, bytes | None]:
    """Read the files in one folder that may be saved; None for an unusable one."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    opened = os.open(copy, flags)
    try:
        # One step at a time, because O_NOFOLLOW only checks the last part of a path.
        for name in folder.split("/"):
            try:
                inner = os.open(name, flags, dir_fd=opened)
            except FileNotFoundError:
                return {}
            os.close(opened)
            opened = inner
        paths = [f"{folder}/{name}" for name in sorted(os.listdir(opened))]
        return {
            path: _read(PurePosixPath(path).name, opened)
            for path in paths
            if _SAVED.fullmatch(path)
        }
    finally:
        os.close(opened)


def _read(target: str | Path, folder: int | None = None) -> bytes | None:
    """Read a file; None if it is a link, a special file, unreadable or too large."""
    try:
        with _open(target, folder) as file:
            content = file.read(_MAX_READ + 1)
    except OSError:
        return None
    return content if len(content) <= _MAX_READ else None


def _open(target: str | Path, folder: int | None = None) -> BinaryIO:
    """Open a regular file; fail on a link and don't wait on a pipe."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    descriptor = os.open(target, flags, dir_fd=folder)
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise OSError(f"Not a regular file: {target}")
    return os.fdopen(descriptor, "rb")


def _is_text(content: bytes) -> bool:
    try:
        content.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return b"\0" not in content and len(content) <= _MAX_SIZE


def _blob_id(file: BinaryIO, size: int, length: int) -> str:
    """Compute the id git gives a file's content; 64 digits in a SHA-256 repo."""
    algorithm = hashlib.sha256 if length == 64 else hashlib.sha1
    result = algorithm(b"blob %d\0" % size)
    while chunk := file.read(1024 * 1024):
        result.update(chunk)
    return result.hexdigest()


def _ignored(repo: Path, paths: list[str]) -> set[str]:
    request = "".join(f"{path}\0" for path in paths).encode()
    try:
        output = git(repo, "check-ignore", "--stdin", "-z", input=request)
    except GitError as error:
        if error.returncode != 1:  # 1 means that nothing matched
            raise
        return set()
    return set(output.decode().split("\0")[:-1])


def _changed_elsewhere(
    repo: Path, copy: Path, base: Files, known: set[str]
) -> list[str]:
    """List the other new or changed files."""
    changed = []

    def add_unreadable(error: OSError) -> None:
        changed.append(Path(error.filename).relative_to(copy).as_posix())

    for folder, subfolders, names in os.walk(copy, onerror=add_unreadable):
        subfolders[:] = [name for name in subfolders if name not in _UNREMARKABLE]
        links = [name for name in subfolders if os.path.islink(Path(folder, name))]
        for name in names + links:
            path = Path(folder, name).relative_to(copy).as_posix()
            if path not in known and (
                path not in base or _differs(repo, Path(folder, name), base[path][1])
            ):
                changed.append(path)
    return changed


def _differs(repo: Path, target: Path, blob: str) -> bool:
    size = int(git(repo, "cat-file", "-s", blob))
    try:
        with _open(target) as file:
            if os.fstat(file.fileno()).st_size != size:
                return True
            return _blob_id(file, size, len(blob)) != blob
    except OSError:
        return True


def _packable(copy: Path, paths: list[str]) -> list[str]:
    """Pick the regular files that are safe to unpack, up to a total size."""
    packable, space = [], _MAX_ZIPPED
    for path in paths:
        parts = path.split("/")
        # Git runs commands from the config of a repo, and takes any folder for one
        # that has a HEAD file and the right neighbours.
        if (
            not all(_SAFE_TO_UNPACK.fullmatch(part) for part in parts)
            or ".git" in path.casefold().split("/")
            or parts[-1].casefold() == "head"
        ):
            continue
        try:
            with _open(copy / path) as file:
                size = os.fstat(file.fileno()).st_size
        except OSError:
            continue
        if size <= space:
            space -= size
            packable.append(path)
    return packable


def _pack(copy: Path, paths: list[str], target: Path) -> None:
    with zipfile.ZipFile(target, "x", zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            with (
                _open(copy / path) as file,
                archive.open(path, "w", force_zip64=True) as packed,
            ):
                shutil.copyfileobj(file, packed)


# --- Writing the branch


def _write_tree(repo: Path, base: str, files: Files, deleted: set[str]) -> str:
    removals = dict.fromkeys(deleted, ("0", "0" * len(base)))
    lines = "".join(
        f"{mode} {blob}\t{path}\0" for path, (mode, blob) in (removals | files).items()
    )
    with tempfile.TemporaryDirectory() as scratch:
        env = {"GIT_INDEX_FILE": str(Path(scratch, "index"))}
        git(repo, *SCRATCH_INDEX, "read-tree", base, env=env)
        update = ("update-index", "-z", "--index-info")
        git(repo, *SCRATCH_INDEX, *update, input=lines.encode(), env=env)
        return git(repo, *SCRATCH_INDEX, "write-tree", env=env).decode().strip()


def _changes(before: Files, after: Files) -> list[Change]:
    changes = []
    for path in sorted(before.keys() | after.keys()):
        if path not in before:
            changes.append(Change(path, "added"))
        elif path not in after:
            changes.append(Change(path, "deleted"))
        elif before[path] != after[path]:
            changes.append(Change(path, "modified"))
    return changes


def _commit(repo: Path, session: Session, title: str | None, tree: str) -> str:
    # clean() keeps line breaks, and a subject has none.
    subject = " ".join(clean(title or "").split()) or "Agent session"
    message = f"{subject}\n\n{clean(session.summary)}".strip() + "\n"
    command = ("commit-tree", tree, "-p", session.base)
    return git(repo, *command, input=message.encode()).decode().strip()


def _branches(repo: Path) -> set[str]:
    layout = "--format=%(refname:lstrip=2)"
    return set(os.fsdecode(git(repo, "for-each-ref", layout, "refs/heads/")).split())
