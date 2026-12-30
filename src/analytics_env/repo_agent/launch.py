"""``make agent``: chat with an analyst that works on a copy of this repo in a VM.

When the chat ends, its work is saved to a git branch for you to review.
"""

import asyncio
import os
import signal
import subprocess
from collections.abc import Callable, Coroutine
from datetime import datetime
from pathlib import Path

from dotenv import find_dotenv, load_dotenv
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.exceptions import UserError
from pydantic_ai.models import infer_model
from pydantic_ai_pax import chat
from pydantic_ai_pax.commands import Command
from pydantic_ai_pax.config import Settings

from analytics_env.agent import build_repo_agent, resolve_model
from analytics_env.knowledge import load_knowledge
from analytics_env.repo_agent.save import save_session
from analytics_env.repo_agent.session import Session, clean, unsaved_sessions
from analytics_env.repo_agent.summary import format_summary
from analytics_env.repo_agent.vm import (
    SessionRunning,
    VMStillRunning,
    delete_vms,
    ensure_packages,
    make_sandbox,
    one_session,
    unsupported_reason,
)
from analytics_env.repo_agent.workcopy import (
    GitError,
    export_copy,
    git,
    head,
    repo_root,
    uncommitted,
    unmerged_branches,
)

_SESSIONS = Path(".agent", "sessions")


class _NoGitCommands(AbstractCapability[None]):
    """Replace Pax's git commands, which would work on the user's own checkout."""

    def get_commands(self, context: object) -> list[Command]:
        reply = (
            "The agent's work is saved to a branch when you leave with /exit. "
            "Use git in your own terminal for anything else."
        )
        return [
            Command(
                name=name,
                description="Not used here: /exit saves the work to a branch",
                handler=lambda _: reply,
                raw=True,  # or a lone apostrophe in a message would be an error
            )
            for name in ("commit", "push", "pr")
        ]


def run_session(
    repo: Path,
    converse: Callable[[Session], Coroutine[None, None, None]],
    stop_vms: Callable[[], None],
    say: Callable[[str], None],
) -> int:
    """Let `converse` work on a copy of the last commit, then save it to a branch.

    Nothing is saved until `stop_vms` returns: a running VM could change the files
    while they are being read. An error that ends the conversation is raised last.
    """
    base = head(repo)
    if paths := uncommitted(repo):
        say("The agent works on your last commit, so it won't see your changes to:")
        for path in paths:
            say(f"  {clean(path)}")
    if branches := unmerged_branches(repo):
        say("It also won't know what is on these branches, which you haven't merged:")
        for branch in branches:
            say(f"  {clean(branch)}")
    # The pattern also matches every agent/... branch.
    names = git(repo, "for-each-ref", "--format=%(refname)", "refs/heads/agent")
    if b"refs/heads/agent" in names.splitlines():
        say(
            "Your branch named agent keeps git from creating agent/... branches. "
            "Rename it first: git branch -m agent <new name>"
        )
        return 1
    data = repo / "data"
    if not data.exists():
        data.mkdir()
        say("Created an empty data/ folder. Put the files to analyse there.")

    started = datetime.now().astimezone()
    folder = repo / _SESSIONS / f"{started:%Y-%m-%d-%H%M%S}"
    session = Session(folder=folder, base=base, started=started)
    export_copy(repo, base, session.copy)
    (session.copy / "data").mkdir(exist_ok=True)  # where the VM mounts the real one
    session.write()

    chat_error = None
    try:
        asyncio.run(converse(session))
    except BaseException as error:
        chat_error = error

    try:
        stop_vms()
    except VMStillRunning as error:
        say(f"Nothing was saved: {error}")
        say(f"The agent's files are in {session.copy}")
        say("The next `make agent` removes the VM and saves them.")
        saved = False
    else:
        saved = _save(repo, session, say)

    if chat_error is not None:
        raise chat_error
    return 0 if saved else 1


def save_leftovers(repo: Path, say: Callable[[str], None]) -> None:
    """Save the work of sessions that a crash or a closed terminal cut off.

    Call this only when no VM is running.
    """
    for folder in unsaved_sessions(repo / _SESSIONS):
        try:
            session = Session.read(folder)
        except (ValueError, KeyError, TypeError):
            say(f"Can't read the record of a session that was cut off: {folder}")
            say("Delete that folder once you have looked for work to keep.")
            continue
        say(
            f"Saving the session of {session.started:%Y-%m-%d %H:%M}, which was cut off:"
        )
        _save(repo, session, say)


def _save(repo: Path, session: Session, say: Callable[[str], None]) -> bool:
    try:
        saved = save_session(repo, session)
    except BaseException as error:
        say(f"Saving failed: {clean(str(error)) or type(error).__name__}")
        say(f"The agent's files are still in {session.copy}")
        say("Look at them there, but don't run anything, git included.")
        say(f"The next `make agent` tries again. To give up, delete {session.folder}")
        if not isinstance(error, Exception):
            raise
        return False
    branch = os.fsdecode(git(repo, "branch", "--show-current")).strip()
    say(format_summary(saved, branch or session.base))
    return True


def _start(repo: Path, state: Path) -> int:
    infer_model(resolve_model())  # fails without a model key, before the download
    home = state / "boxlite"
    asyncio.run(delete_vms(home))  # a crash or a closed terminal can leave some behind
    save_leftovers(repo, print)
    packages = ensure_packages(repo, state / "packages")

    async def converse(session: Session) -> None:
        sandbox = make_sandbox(session.copy, repo / "data", packages)
        knowledge = load_knowledge(session.copy / "knowledge")
        await chat(
            build_repo_agent(session, sandbox, knowledge),
            deps=None,
            plugins=[_NoGitCommands()],
            load_plugins=False,
            on_resumable_exit=lambda *_: None,
            # Full permissions are only acceptable because the VM is attached.
            settings=Settings(permissions="full", model=None, code_mode=False),
        )

    def stop_vms() -> None:
        # Ctrl+C must not cut this short; delete_vms gives up by itself in the end.
        print("Stopping the VM...")
        previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            asyncio.run(delete_vms(home))
        finally:
            signal.signal(signal.SIGINT, previous)

    return run_session(repo, converse, stop_vms, print)


def main() -> int:
    load_dotenv(find_dotenv(usecwd=True))
    if reason := unsupported_reason():
        print(reason)
        print("Run `make query-agent` for the agent that only queries your data.")
        return 1
    try:
        repo = repo_root(Path.cwd())
        state = repo / ".agent"
        with one_session(state):
            return _start(repo, state)
    except (
        GitError,
        SessionRunning,
        VMStillRunning,
        UserError,  # a missing model key, for one
        subprocess.CalledProcessError,
    ) as error:
        print(f"Can't run the agent: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
