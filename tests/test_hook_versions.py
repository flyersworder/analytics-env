"""Git hook versions must match the tool versions locked in uv.lock.

CI lints through the hooks in .pre-commit-config.yaml, while `make format` and
editors use the locked tools. Dependabot bumps uv.lock but not the hook revs,
so without this check the two drift apart silently. When it fails, run
`make sync-hooks`.
"""

import pytest
import yaml
from sync_hook_versions import (
    CONFIG,
    HOOK_PACKAGES,
    LOCK,
    locked_versions,
    sync_revs,
)


def _hook_revs(config_text):
    config = yaml.safe_load(config_text)
    return {repo["repo"]: repo["rev"] for repo in config["repos"] if "rev" in repo}


def test_every_mapped_hook_is_configured():
    """Catch a renamed or removed hook repo, which would make the check vacuous."""
    missing = set(HOOK_PACKAGES) - set(_hook_revs(CONFIG.read_text()))
    assert not missing, f"Hooks not found in .pre-commit-config.yaml: {missing}"


@pytest.mark.parametrize(
    ("repo", "package"), HOOK_PACKAGES.items(), ids=HOOK_PACKAGES.values()
)
def test_hook_rev_matches_lock(repo, package):
    rev = _hook_revs(CONFIG.read_text())[repo].removeprefix("v")
    locked = locked_versions(LOCK.read_text())[package]
    assert rev == locked, (
        f"{package}: .pre-commit-config.yaml has rev {rev}, uv.lock has {locked}. "
        f"Run `make sync-hooks`."
    )


def test_sync_updates_only_mapped_revs():
    before = CONFIG.read_text()
    after, changes = sync_revs(before, dict.fromkeys(HOOK_PACKAGES.values(), "99.1.2"))

    old_revs, new_revs = _hook_revs(before), _hook_revs(after)
    for repo, old in old_revs.items():
        prefix = "v" if old.startswith("v") else ""
        expected = f"{prefix}99.1.2" if repo in HOOK_PACKAGES else old
        assert new_revs[repo] == expected

    # Everything else, comments included, is untouched.
    changed = [
        new
        for old, new in zip(before.splitlines(), after.splitlines(), strict=True)
        if old != new
    ]
    assert len(changed) == len(changes) == len(HOOK_PACKAGES)
    assert all(line.strip().startswith("rev:") for line in changed)


def test_sync_is_a_no_op_when_versions_match():
    config = CONFIG.read_text()
    versions = {
        package: _hook_revs(config)[repo].removeprefix("v")
        for repo, package in HOOK_PACKAGES.items()
    }
    assert sync_revs(config, versions) == (config, [])


def test_sync_fails_when_a_hook_is_missing():
    with pytest.raises(ValueError, match="No 'rev:' found"):
        sync_revs("repos: []\n", dict.fromkeys(HOOK_PACKAGES.values(), "1.0.0"))
