"""Set git hook versions in .pre-commit-config.yaml to those locked in uv.lock.

Dependabot bumps uv.lock but not the hook revs, and tests/test_hook_versions.py
fails until they match. Run this with `make sync-hooks`.

Edits the file as text, because loading and dumping YAML would drop its comments.
"""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / ".pre-commit-config.yaml"
LOCK = ROOT / "uv.lock"

# Hook repo URL -> the package it runs, as named in uv.lock.
HOOK_PACKAGES = {
    "https://github.com/astral-sh/ruff-pre-commit": "ruff",
    "https://github.com/sqlfluff/sqlfluff": "sqlfluff",
    "https://github.com/flyersworder/sqlnbfmt": "sqlnbfmt",
    "https://github.com/kynan/nbstripout": "nbstripout",
}


def locked_versions(lock_text: str) -> dict[str, str]:
    """Map each package in uv.lock to its version."""
    packages = tomllib.loads(lock_text)["package"]
    return {pkg["name"]: pkg["version"] for pkg in packages if "version" in pkg}


def sync_revs(config: str, locked: dict[str, str]) -> tuple[str, list[str]]:
    """Return ``config`` with hook revs set to ``locked``, and what changed.

    Keeps each rev's ``v`` prefix, or lack of one: it must match the repo's tags.
    """
    changes = []
    for repo, package in HOOK_PACKAGES.items():
        pattern = rf"(- repo: {re.escape(repo)}\n\s+rev: v?)(\S+)"
        match = re.search(pattern, config)
        if match is None:
            msg = f"No 'rev:' found right after '- repo: {repo}'."
            raise ValueError(msg)
        old, new = match[2], locked[package]
        if old != new:
            config = config[: match.start(2)] + new + config[match.end(2) :]
            changes.append(f"{package}: {old} -> {new}")
    return config, changes


def main() -> None:
    config, changes = sync_revs(CONFIG.read_text(), locked_versions(LOCK.read_text()))
    if changes:
        CONFIG.write_text(config)
    print("\n".join(changes) or "Hook versions already match uv.lock.")


if __name__ == "__main__":
    main()
