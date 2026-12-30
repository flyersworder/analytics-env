"""Shared test fixtures for analytics-env."""

import os
import shutil
import subprocess

import pytest

_REPO_FILES = {
    ".gitignore": "data/\noutputs/\n.env\n.agent/\n",
    "README.md": "hello\n",
    "src/tool.py": "def tool():\n    return 1\n",
    "notebooks/old.ipynb": '{"cells": [], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}\n',
    "knowledge/guide.md": "# Guide\n",
}
_IGNORED_FILES = {".env": "API_KEY=secret\n", "data/sales.csv": "region,sales\n"}


@pytest.fixture
def git_isolation(tmp_path, monkeypatch):
    """Keep the developer's git setup and a surrounding git hook out of a test."""
    if shutil.which("git") is None:  # as in the repo agent's VM
        (pytest.fail if os.environ.get("CI") else pytest.skip)("needs git")
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("LC_ALL", "C")  # some tests match git's messages


@pytest.fixture
def repo(tmp_path, git_isolation):
    """A real git repo with one commit and some ignored files."""
    root = (tmp_path / "repo").resolve()
    for name, text in (_REPO_FILES | _IGNORED_FILES).items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    for args in (
        ["init", "--initial-branch=main"],
        ["config", "user.name", "Test"],
        ["config", "user.email", "test@example.com"],
        ["add", "."],
        ["commit", "-m", "initial"],
    ):
        subprocess.run(["git", "-C", root, *args], check=True, capture_output=True)
    return root
