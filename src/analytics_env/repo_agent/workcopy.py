"""Read the user's repo and export its last commit to a scratch copy."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

# Git sets these for hooks, and they would override the repo we ask for.
_REPO_VARIABLES = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")
FILE_MODES = ("100644", "100755")
# For git commands that write a scratch index.
SCRATCH_INDEX = (
    # Refuse disguised spellings of ".git" on every platform.
    *("-c", "core.protectHFS=true", "-c", "core.protectNTFS=true"),
    # A split index would leave a part of itself in the user's .git folder.
    *("-c", "core.splitIndex=false"),
)


class GitError(RuntimeError):
    """A git command failed; the message is git's own, when it gave one."""

    def __init__(self, message: str, returncode: int | None = None) -> None:
        super().__init__(message)
        self.returncode = returncode


def git(
    repo: Path,
    *args: str,
    input: bytes | None = None,
    env: dict[str, str] | None = None,
) -> bytes:
    """Run git in `repo`, without its hooks, and return its output."""
    inherited = {k: v for k, v in os.environ.items() if k not in _REPO_VARIABLES}
    # Hooks would also run for a scratch index or a new branch.
    no_hooks = f"core.hooksPath={os.devnull}"
    result = subprocess.run(
        ["git", "-C", repo, "-c", no_hooks, *args],
        input=input,
        env=inherited | (env or {}),
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        message = result.stderr.strip() or result.stdout.strip()
        raise GitError(
            message.decode(errors="replace")
            or f"git {_subcommand(args)} failed with exit code {result.returncode}",
            result.returncode,
        )
    return result.stdout


def _subcommand(args: tuple[str, ...]) -> str:
    """Pick the command name out of `args`, past any options before it."""
    words = iter(args)
    for word in words:
        if word == "-c":
            next(words, None)
        elif not word.startswith("-"):
            return word
    return ""


def repo_root(start: Path) -> Path:
    output = git(start, "rev-parse", "--show-toplevel")
    return Path(os.fsdecode(output.removesuffix(b"\n")))


def head(repo: Path) -> str:
    try:
        output = git(repo, "rev-parse", "--verify", "HEAD^{commit}")
    except GitError:
        if not _has_no_commits(repo):
            raise
        raise GitError(
            "Commit something first: the agent works on a copy of the last commit."
        ) from None
    return output.decode().strip()


def _has_no_commits(repo: Path) -> bool:
    status = git(
        repo,
        "--no-optional-locks",
        "status",
        "--porcelain=v2",
        "--branch",
        "--untracked-files=no",
    )
    return b"# branch.oid (initial)" in status.splitlines()


def base_files(repo: Path, base: str) -> dict[str, tuple[str, str]]:
    """Map every path in commit `base` to its mode and blob id."""
    listing = git(repo, "ls-tree", "-r", "-z", "--full-tree", base)
    files = {}
    for entry in listing.split(b"\0")[:-1]:
        details, path = entry.split(b"\t", 1)
        mode, _, blob = details.decode().split()
        files[os.fsdecode(path)] = (mode, blob)
    return files


def export_copy(repo: Path, base: str, dest: Path) -> None:
    """Write the regular files of commit `base` into a new folder, byte for byte."""
    _check_paths(repo, base)
    # Not `git archive`: .gitattributes can make it drop or rewrite files.
    files = {
        path: entry
        for path, entry in base_files(repo, base).items()
        if entry[0] in FILE_MODES
    }
    request = "".join(f"{blob}\n" for _, blob in files.values())
    blobs = _read_batch(git(repo, "cat-file", "--batch", input=request.encode()))

    dest.mkdir(parents=True)
    try:
        for (path, (mode, _)), content in zip(files.items(), blobs, strict=True):
            target = dest / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            if mode == "100755":
                target.chmod(0o755)
        _check_names(dest, set(files))
    except BaseException as error:
        shutil.rmtree(dest, ignore_errors=True)
        if isinstance(error, (FileExistsError, NotADirectoryError, IsADirectoryError)):
            raise _name_clash([error.filename]) from None
        raise


def _check_names(dest: Path, expected: set[str]) -> None:
    """Raise if this disk stored some files under each other's names."""
    stored = {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()}
    if missing := sorted(expected - stored):
        raise _name_clash(missing)


def _name_clash(names: list[str]) -> GitError:
    return GitError(
        "This disk can't keep apart all names in the commit, probably because "
        f"some differ only in letter case: {', '.join(map(str, names))}"
    )


def _check_paths(repo: Path, base: str) -> None:
    """Raise if `base` holds a path that git's own checkout would refuse."""
    # Loading a scratch index applies git's rules without touching the user's.
    with tempfile.TemporaryDirectory() as scratch:
        git(
            repo,
            *SCRATCH_INDEX,
            "read-tree",
            base,
            env={"GIT_INDEX_FILE": str(Path(scratch) / "index")},
        )


def _read_batch(output: bytes) -> list[bytes]:
    """Split `cat-file --batch` output: a "<id> <type> <size>" line, then the bytes."""
    contents, start = [], 0
    while start < len(output):
        end = output.index(b"\n", start)
        size = int(output[start:end].split()[-1])
        contents.append(output[end + 1 : end + 1 + size])
        start = end + 1 + size + 1
    return contents


def uncommitted(repo: Path) -> list[str]:
    """List the paths that differ from the last commit, ignored files aside."""
    # --no-optional-locks: a plain status may rewrite the user's index.
    output = git(
        repo,
        "--no-optional-locks",
        "status",
        "--porcelain",
        "-z",
        "--untracked-files=all",
    )
    entries = iter(output.split(b"\0")[:-1])
    paths = set()
    for entry in entries:
        status, path = entry[:2], entry[3:]
        paths.add(os.fsdecode(path))
        # A rename or copy is followed by the path it came from.
        if b"R" in status or b"C" in status:
            paths.add(os.fsdecode(next(entries)))
    return sorted(paths)


def unmerged_branches(repo: Path) -> list[str]:
    """List the agent/* branches not yet merged into HEAD."""
    output = git(
        repo,
        "for-each-ref",
        "--format=%(refname:lstrip=2)",
        "--no-merged=HEAD",
        "refs/heads/agent/",
    )
    return os.fsdecode(output).splitlines()
