import os
import platform
import subprocess
import sys
from pathlib import Path

import pytest

from analytics_env.repo_agent import vm


@pytest.mark.parametrize(
    ("system", "machine", "kvm", "expected"),
    [
        ("darwin", "arm64", False, None),
        ("darwin", "x86_64", False, "Apple Silicon"),
        ("win32", "AMD64", False, "Apple Silicon"),
        ("linux", "x86_64", False, "/dev/kvm"),
        ("linux", "x86_64", True, None),
        ("linux", "aarch64", True, None),
    ],
)
def test_unsupported_reason(monkeypatch, system, machine, kvm, expected):
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setattr(sys, "version_info", (3, 12, 8))
    monkeypatch.setattr(platform, "machine", lambda: machine)
    monkeypatch.setattr(os, "access", lambda path, mode: kvm)
    reason = vm.unsupported_reason()
    if expected is None:
        assert reason is None
    else:
        assert expected in reason


def test_python_without_a_boxlite_wheel_is_unsupported(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(sys, "version_info", (3, 15, 0))
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    assert "Python" in vm.unsupported_reason()


def test_a_second_session_is_refused_until_the_first_ends(tmp_path):
    state = tmp_path / ".agent"
    with (
        vm.one_session(state),
        pytest.raises(vm.SessionRunning),
        vm.one_session(state),
    ):
        pass
    with vm.one_session(state):
        assert (state / "lock").is_file()


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "uv.lock").write_text("first", encoding="utf-8")
    return root


@pytest.fixture
def uv(monkeypatch):
    """Stand in for uv; return the commands it got. Set `fail` to break the install."""

    class Uv(list):
        fail = False

    calls = Uv()

    def run(command, *, check, cwd):
        assert check
        calls.append((command, cwd))
        if command[:3] == ["uv", "pip", "install"]:
            target = Path(command[command.index("--target") + 1])
            target.mkdir()
            (target / "pandas.py").write_text("", encoding="utf-8")
            if calls.fail:
                raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    return calls


def test_packages_are_installed_once_per_lockfile(project, tmp_path, uv, capsys):
    cache = tmp_path / "packages"
    first = vm.ensure_packages(project, cache)
    assert first == cache / "a7937b64b8caa58f"  # sha256("first")
    assert (first / "pandas.py").is_file()
    assert "Linux packages" in capsys.readouterr().out

    (export, export_cwd), (install, _) = uv
    assert export_cwd == project
    assert export[:2] == ["uv", "export"]
    assert "--locked" in export
    assert "--extra" not in export  # the core packages are enough for an analysis
    assert "--require-hashes" in install
    assert "aarch64-unknown-linux-gnu" in install

    assert vm.ensure_packages(project, cache) == first
    assert len(uv) == 2
    assert capsys.readouterr().out == ""

    (project / "uv.lock").write_text("second", encoding="utf-8")
    assert vm.ensure_packages(project, cache) != first
    assert len(uv) == 4


def test_a_failed_install_leaves_nothing(project, tmp_path, uv):
    cache = tmp_path / "packages"
    uv.fail = True
    with pytest.raises(subprocess.CalledProcessError):
        vm.ensure_packages(project, cache)
    assert list(cache.iterdir()) == []

    uv.fail = False
    assert (vm.ensure_packages(project, cache) / "pandas.py").is_file()


def test_the_sandbox_gets_three_folders_and_no_network(tmp_path):
    pytest.importorskip("boxlite")
    copy, data, packages = (tmp_path / name for name in ("copy", "data", "packages"))
    sandbox = vm.make_sandbox(copy, data, packages)
    assert sandbox.box_options == {
        "volumes": [
            (str(copy), "/project", False),
            (str(data), "/project/data", True),
            (str(packages), "/site", True),
        ]
    }
    assert sandbox.allow_internet_access is False
    assert sandbox.allowed_hosts is None
    assert sandbox.working_dir == "/project"
    assert sandbox.env == {
        "PYTHONPATH": "/site:/project/src",
        "JUPYTER_PATH": "/site/share/jupyter",
        "PATH": "/site/bin:/usr/local/bin:/usr/bin:/bin",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
