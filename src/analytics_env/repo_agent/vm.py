"""The BoxLite micro-VM the repo agent works in, and the packages it finds there."""

from __future__ import annotations

import asyncio
import fcntl
import functools
import hashlib
import os
import platform
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pydantic_ai_harness.boxlite_sandbox import BoxLiteSandbox


class SessionRunning(RuntimeError):
    """Another session of this repo's agent is still open."""


class VMStillRunning(RuntimeError):
    """A VM couldn't be deleted, so it may still change the session's files."""


# How long to keep trying to delete the VMs.
_DELETE_SECONDS = 30


def unsupported_reason() -> str | None:
    """Say why this machine can't run the VM, or return None if it can."""
    if platform.python_implementation() != "CPython" or sys.version_info >= (3, 15):
        return "The agent's VM needs CPython 3.12 to 3.14."
    machine = (sys.platform, platform.machine())
    if machine == ("darwin", "arm64"):
        return None
    if machine not in {("linux", "x86_64"), ("linux", "aarch64")}:
        return "The agent's VM needs a Mac with Apple Silicon, or Linux with KVM."
    if not os.access("/dev/kvm", os.R_OK | os.W_OK):
        return "The agent's VM needs read and write access to /dev/kvm."
    return None


def ensure_packages(repo: Path, cache: Path) -> Path:
    """Return a folder with Linux builds of the locked packages; install it if needed."""
    digest = hashlib.sha256((repo / "uv.lock").read_bytes()).hexdigest()
    folder = cache / digest[:16]
    if folder.exists():
        return folder

    print("Downloading Linux packages for the agent, once per uv.lock.")
    arch = "x86_64" if platform.machine() == "x86_64" else "aarch64"
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as scratch:
        requirements = str(Path(scratch, "req.txt"))
        target = Path(scratch, "site")
        # fmt: off
        export = [
            "uv", "export", "--quiet", "--locked", "--no-emit-project",
            "-o", requirements,
        ]
        install = [
            "uv", "pip", "install", "--require-hashes", "--no-deps",
            "--only-binary", ":all:", "--python-version", "3.12",
            "--python-platform", f"{arch}-unknown-linux-gnu",
            "--target", str(target), "-r", requirements,
        ]
        # fmt: on
        subprocess.run(export, check=True, cwd=repo)
        subprocess.run(install, check=True, cwd=repo)
        target.rename(folder)
    return folder


@contextmanager
def one_session(state: Path) -> Iterator[None]:
    """Hold the repo's session lock: each start deletes the VMs it finds."""
    state.mkdir(parents=True, exist_ok=True)
    with (state / "lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SessionRunning(
                "Another agent session is open in this repo. Close it first."
            ) from None
        yield


async def delete_vms(home: Path) -> int:
    """Delete every VM in this BoxLite home, and return how many there were.

    Raises VMStillRunning if that isn't confirmed in time. BoxLite refuses to remove a
    VM while something else happens to it, so this tries until it finds none left.
    """
    runtime = _open_runtime(home)
    found: set[str] = set()
    failure = None
    try:
        async with asyncio.timeout(_DELETE_SECONDS):
            while True:
                try:
                    boxes = await runtime.list_info()
                    if not boxes:
                        return len(found)
                    found.update(box.id for box in boxes)
                    # Together, so that one that fails or hangs doesn't hold up the rest.
                    results = await asyncio.gather(
                        *(runtime.remove(box.id, force=True) for box in boxes),
                        return_exceptions=True,
                    )
                    errors = [r for r in results if isinstance(r, BaseException)]
                    failure = errors[0] if errors else failure
                except Exception as error:
                    failure = error
                await asyncio.sleep(0.05)
    except TimeoutError:
        raise VMStillRunning(
            f"The agent's VM couldn't be deleted ({failure or 'no answer from BoxLite'})."
        ) from failure


@functools.cache
def _open_runtime(home: Path):
    """Make `home` this process's BoxLite home; a second runtime on it would fail."""
    import boxlite

    home.mkdir(parents=True, exist_ok=True)
    boxlite.Boxlite.init_default(boxlite.Options(home_dir=str(home)))
    return boxlite.Boxlite.default()


def make_sandbox(copy: Path, data: Path, packages: Path) -> BoxLiteSandbox[None]:
    """Describe the VM. These three folders are all it gets from the host."""
    from pydantic_ai_harness.boxlite_sandbox import BoxLiteSandbox

    return BoxLiteSandbox(
        image="python:3.12-slim",
        cpus=4,
        memory_mb=4096,
        allow_internet_access=False,
        working_dir="/project",
        env={
            "PYTHONPATH": "/site:/project/src",
            "JUPYTER_PATH": "/site/share/jupyter",
            "PATH": "/site/bin:/usr/local/bin:/usr/bin:/bin",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        box_options={
            "volumes": [  # host folder, folder in the VM, read-only
                (str(copy), "/project", False),
                (str(data), "/project/data", True),
                (str(packages), "/site", True),
            ]
        },
    )
