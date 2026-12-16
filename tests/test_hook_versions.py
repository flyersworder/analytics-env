"""Git hook versions must match the tool versions locked in uv.lock.

CI lints through the hooks in .pre-commit-config.yaml, while `make format` and
editors use the locked tools. Dependabot bumps uv.lock but not the hook revs,
so without this check the two drift apart silently. When it fails, set the
hook's `rev:` to the locked version shown in the message.
"""

import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent

# Hook repo URL -> the package it runs, as named in uv.lock.
HOOK_PACKAGES = {
    "https://github.com/astral-sh/ruff-pre-commit": "ruff",
    "https://github.com/sqlfluff/sqlfluff": "sqlfluff",
    "https://github.com/flyersworder/sqlnbfmt": "sqlnbfmt",
    "https://github.com/kynan/nbstripout": "nbstripout",
}


def _hook_revs():
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text())
    return {repo["repo"]: repo["rev"] for repo in config["repos"] if "rev" in repo}


def _locked_versions():
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    return {pkg["name"]: pkg["version"] for pkg in lock["package"]}


def test_every_mapped_hook_is_configured():
    """Catch a renamed or removed hook repo, which would make the check vacuous."""
    missing = set(HOOK_PACKAGES) - set(_hook_revs())
    assert not missing, f"Hooks not found in .pre-commit-config.yaml: {missing}"


@pytest.mark.parametrize(
    ("repo", "package"), HOOK_PACKAGES.items(), ids=HOOK_PACKAGES.values()
)
def test_hook_rev_matches_lock(repo, package):
    rev = _hook_revs()[repo].removeprefix("v")
    locked = _locked_versions()[package]
    assert rev == locked, (
        f"{package}: .pre-commit-config.yaml has rev {rev}, uv.lock has {locked}. "
        f"Set the hook's rev to the locked version."
    )
