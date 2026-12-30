import asyncio
import os
import shutil
import signal
import subprocess
from types import SimpleNamespace

import pytest
from pydantic_ai.capabilities import LocalWorkspace
from pydantic_ai.models.function import FunctionModel
from pydantic_ai_pax.config.project_settings import ProjectSettings
from pydantic_ai_pax.config.settings_store import SettingsStore
from pydantic_ai_pax.runtime.git_actions import git_commands
from pydantic_ai_pax.runtime.session_runtime import create_shell
from rich.console import Console

from analytics_env.repo_agent import launch, vm
from analytics_env.repo_agent.session import Session


def git(repo, *args):
    result = subprocess.run(
        ["git", "-C", repo, *args], check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def agent_branches(repo):
    return git(repo, "branch", "--list", "agent/*", "--format=%(refname:short)").split()


def write_note(session):
    (session.copy / "knowledge" / "ev.md").write_text("EV note\n", encoding="utf-8")
    session.title = "EV share"


async def converse(session):
    write_note(session)


def run(repo, converse=converse):
    """Run a session; return its exit code and what the user was told."""
    said = []
    code = launch.run_session(repo, converse, lambda: None, said.append)
    return code, "\n".join(said)


def test_the_work_is_on_a_branch_afterwards(repo):
    code, said = run(repo)
    [branch] = agent_branches(repo)
    assert code == 0
    assert branch.endswith("-ev-share")
    assert git(repo, "show", f"{branch}:knowledge/ev.md") == "EV note"
    assert f"git diff main...{branch}" in said
    assert list((repo / ".agent" / "sessions").iterdir()) == []


def test_the_summary_names_the_commit_when_detached(repo):
    git(repo, "checkout", "--detach")
    _, said = run(repo)
    assert f"git diff {git(repo, 'rev-parse', 'HEAD')}..." in said


def test_the_agent_starts_with_the_last_commit_and_a_record(repo):
    seen = {}

    async def look(session):
        seen["files"] = {p.name for p in session.copy.iterdir()}
        seen["data"] = list((session.copy / "data").iterdir())
        seen["record"] = Session.read(session.folder)
        seen["session"] = session

    code, said = run(repo, look)
    assert code == 0
    assert "Nothing to review." in said
    assert seen["files"] == {
        ".gitignore",
        "README.md",
        "data",
        "knowledge",
        "notebooks",
        "src",
    }
    assert seen["data"] == []  # only a mount point: the data itself isn't copied
    assert seen["record"] == seen["session"]


@pytest.mark.parametrize(
    "error", [KeyboardInterrupt(), SystemExit(129), RuntimeError()]
)
def test_the_work_is_saved_before_an_error_comes_through(repo, error):
    said = []

    async def fail(session):
        write_note(session)
        raise error

    with pytest.raises(type(error)) as caught:
        launch.run_session(repo, fail, lambda: None, said.append)
    assert caught.value is error
    [branch] = agent_branches(repo)
    assert git(repo, "show", f"{branch}:knowledge/ev.md") == "EV note"
    assert f"Saved to branch {branch}" in "\n".join(said)


def test_a_failed_save_says_where_the_copy_is(repo, monkeypatch):
    def fail(repo, session):
        raise OSError("disk full")

    monkeypatch.setattr(launch, "save_session", fail)
    code, said = run(repo)
    [folder] = (repo / ".agent" / "sessions").iterdir()
    assert code == 1
    assert "disk full" in said
    assert str(folder / "copy") in said
    assert (folder / "copy" / "knowledge" / "ev.md").is_file()


def test_work_from_a_session_that_was_cut_off_is_saved(repo):
    left = []

    async def leave(session):
        write_note(session)
        session.write()
        left.append(session.folder)

    def cut_off():
        raise vm.VMStillRunning("still there")

    launch.run_session(repo, leave, cut_off, lambda _: None)
    assert agent_branches(repo) == []

    said = []
    launch.save_leftovers(repo, said.append)
    [branch] = agent_branches(repo)
    assert git(repo, "show", f"{branch}:knowledge/ev.md") == "EV note"
    assert f"Saved to branch {branch}" in "\n".join(said)
    assert not left[0].exists()

    said.clear()
    launch.save_leftovers(repo, said.append)  # nothing is left
    assert said == []


def test_an_unreadable_record_does_not_stop_the_start(repo):
    folder = repo / ".agent" / "sessions" / "one"
    folder.mkdir(parents=True)
    (folder / "session.json").touch()  # as after a power cut
    said = []
    launch.save_leftovers(repo, said.append)
    assert str(folder) in "\n".join(said)


def test_unmerged_branches_are_listed(repo):
    _, said = run(repo)
    assert "haven't merged" not in said
    [branch] = agent_branches(repo)
    _, said = run(repo)
    assert "haven't merged" in said
    assert f"  {branch}" in said


def test_a_missing_data_folder_is_created(repo):
    shutil.rmtree(repo / "data")
    code, said = run(repo)
    assert code == 0
    assert (repo / "data").is_dir()
    assert "data/" in said


def test_uncommitted_files_are_listed(repo):
    (repo / "README.md").write_text("changed\n", encoding="utf-8")
    code, said = run(repo)
    assert code == 0
    assert "README.md" in said


def test_a_branch_named_agent_stops_the_session(repo):
    git(repo, "branch", "agent")
    code, said = run(repo)
    assert code == 1
    assert "branch named agent" in said
    assert not (repo / ".agent").exists()


def test_an_unsupported_machine_is_pointed_to_the_query_agent(
    repo, monkeypatch, capsys
):
    monkeypatch.chdir(repo)
    monkeypatch.setattr(launch, "load_dotenv", lambda path: None)
    monkeypatch.setattr(launch, "unsupported_reason", lambda: "No VM here.")
    assert launch.main() == 1
    out = capsys.readouterr().out
    assert "No VM here." in out
    assert "make query-agent" in out
    assert not (repo / ".agent").exists()


def test_a_missing_model_key_is_reported_before_the_download(repo, monkeypatch, capsys):
    def download(repo, cache):
        pytest.fail("downloaded packages without a model key")

    monkeypatch.chdir(repo)
    monkeypatch.setenv("LLM_MODEL", "anthropic:claude-opus-5-5")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(launch, "load_dotenv", lambda path: None)
    monkeypatch.setattr(launch, "unsupported_reason", lambda: None)
    monkeypatch.setattr(launch, "ensure_packages", download)
    monkeypatch.setattr(vm, "_open_runtime", lambda home: FakeRuntime([]))
    assert launch.main() == 1
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().out


class FakeRuntime:
    """Stands in for BoxLite. `refuse` answers a removal: None lets it happen."""

    def __init__(self, events, refuse=lambda box, attempt: None):
        self.events = events
        self.refuse = refuse
        self.boxes = set()
        self.attempts = 0

    async def list_info(self):
        return [SimpleNamespace(id=box) for box in sorted(self.boxes)]

    async def remove(self, box, force):
        assert force
        self.attempts += 1
        if error := self.refuse(box, self.attempts):
            raise error
        await asyncio.sleep(0.01)  # an interrupt is delivered here at the latest
        self.boxes.discard(box)
        self.events.append(f"deleted {box}")


@pytest.fixture
def no_vm(tmp_path, monkeypatch):
    """Let the launcher's own session run without a VM, packages or a model."""
    monkeypatch.setenv("LLM_MODEL", "ollama:none")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setattr(launch, "ensure_packages", lambda repo, cache: tmp_path)
    monkeypatch.setattr(launch, "make_sandbox", lambda copy, *_: LocalWorkspace(copy))


@pytest.fixture
def start(repo, no_vm, monkeypatch):
    """Run the launcher's own session with a fake runtime and a fake `chat`."""
    monkeypatch.setattr(vm, "_DELETE_SECONDS", 0.5)
    save_session = launch.save_session

    def start(refuse=lambda box, attempt: None, chat_error=None):
        events = []
        runtime = FakeRuntime(events, refuse)

        async def chat(agent, **options):
            [folder] = (repo / ".agent" / "sessions").iterdir()
            note = folder / "copy" / "knowledge" / "ev.md"
            note.write_text("EV note\n", encoding="utf-8")
            runtime.boxes = {"one", "two"}
            if chat_error:
                raise chat_error

        def save(repo, session):
            events.append(f"saved with {len(runtime.boxes)} VMs")
            return save_session(repo, session)

        monkeypatch.setattr(vm, "_open_runtime", lambda home: runtime)
        monkeypatch.setattr(launch, "chat", chat)
        monkeypatch.setattr(launch, "save_session", save)
        try:
            return launch._start(repo, repo / ".agent"), events
        except BaseException as error:
            return error, events

    return start


DELETED_THEN_SAVED = ["deleted one", "deleted two", "saved with 0 VMs"]


def test_the_vms_are_deleted_before_saving(repo, start):
    code, events = start()
    assert code == 0
    assert events == DELETED_THEN_SAVED
    assert len(agent_branches(repo)) == 1


def test_a_refused_removal_is_tried_again_and_holds_up_no_other(repo, start):
    busy = RuntimeError("another operation is in progress")
    code, events = start(lambda box, n: busy if box == "one" and n < 6 else None)
    assert code == 0
    assert events == ["deleted two", "deleted one", "saved with 0 VMs"]


@pytest.mark.parametrize("interrupts", [1, 2])
def test_interrupts_dont_cut_the_deletion_short(repo, start, interrupts):
    def interrupt(box, attempt):
        if attempt == 1:
            for _ in range(interrupts):
                os.kill(os.getpid(), signal.SIGINT)

    before = signal.getsignal(signal.SIGINT)
    code, events = start(interrupt)
    assert code == 0
    assert events == DELETED_THEN_SAVED
    assert signal.getsignal(signal.SIGINT) is before


@pytest.mark.parametrize("chat_error", [None, KeyboardInterrupt(), RuntimeError()])
def test_nothing_is_saved_while_a_vm_runs(repo, start, capsys, chat_error):
    busy = RuntimeError("another operation is in progress")
    outcome, events = start(lambda box, n: busy if box == "one" else None, chat_error)
    assert outcome == (chat_error or 1)
    assert events == ["deleted two"]
    assert agent_branches(repo) == []
    [folder] = (repo / ".agent" / "sessions").iterdir()
    assert (folder / "copy" / "knowledge" / "ev.md").is_file()
    said = capsys.readouterr().out
    assert str(folder / "copy") in said
    assert "make agent" in said


def test_a_vm_that_cannot_be_listed_counts_as_running(repo, start, monkeypatch):
    async def fail(self):
        raise RuntimeError("no answer")

    monkeypatch.setattr(FakeRuntime, "list_info", fail)
    outcome, events = start()
    assert isinstance(outcome, vm.VMStillRunning)
    assert events == []


@pytest.fixture
def pax(repo, no_vm, tmp_path, monkeypatch):
    """The Pax shell that the launcher's own options give, on the user's checkout."""
    for name in ("XDG_CONFIG_HOME", "XDG_STATE_HOME"):
        monkeypatch.setenv(name, str(tmp_path / name))
    monkeypatch.chdir(repo)
    given = {}

    async def chat(agent, **options):
        given.update(options, agent=agent)

    def call_model(messages, info):
        pytest.fail("called the model")

    build = launch.build_repo_agent
    monkeypatch.setattr(
        launch,
        "build_repo_agent",
        lambda *args: build(*args, FunctionModel(call_model)),
    )
    monkeypatch.setattr(vm, "_open_runtime", lambda home: FakeRuntime([]))
    monkeypatch.setattr(launch, "chat", chat)
    assert launch._start(repo, repo / ".agent") == 0
    return create_shell(
        given["agent"],
        deps=None,
        plugins=given.get("plugins", ()),
        usage_limits=None,
        console=Console(file=(tmp_path / "screen").open("w")),
        settings=given["settings"],
        store=SettingsStore(tmp_path / "config.db"),
        builtin_plugins=(),
        project=ProjectSettings(),
        headless=True,
        load_plugins=given["load_plugins"],
        workspace=repo,
    )


@pytest.mark.parametrize(
    "command",
    ["/commit", "/commit it's done", "/push", "/push confirm", "/pr", "/pr confirm"],
)
def test_paxs_git_commands_leave_the_checkout_alone(repo, pax, command):
    (repo / "README.md").write_text("unfinished\n", encoding="utf-8")
    before = git(repo, "status", "--porcelain"), git(repo, "for-each-ref")
    reply = asyncio.run(pax.commands.execute_async(command))
    assert "/exit" in reply
    assert (git(repo, "status", "--porcelain"), git(repo, "for-each-ref")) == before


def test_every_git_command_of_pax_is_replaced(pax):
    theirs = git_commands(workspace=None, conversation=None, record_usage=None)
    replies = {pax.commands.get(command.name).handler([]) for command in theirs}
    assert len(theirs) >= 3
    assert len(replies) == 1
    # These would work on the user's checkout too, but only come with plugins.
    for name in ("workspace", "worktree", "diffs", "cd"):
        assert name not in pax.commands
