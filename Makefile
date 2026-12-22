.PHONY: setup setup-all lint format sync-hooks test docs clean

# Core + LLM + dev tooling. The pdf extra pulls in docling/torch (several GB),
# so it is opt-in via `make setup-all`.
setup:
	uv sync --extra llm --extra dev
	prek install

setup-all:
	uv sync --all-extras
	prek install

# Runs every hook, exactly as CI does.
lint:
	prek run --all-files

format:
	uv run ruff check --fix .
	uv run ruff format .

# Dependabot bumps uv.lock but not the hook revs; this brings them back in line.
sync-hooks:
	uv run python scripts/sync_hook_versions.py

test:
	uv run pytest -v

# Requires Quarto (https://quarto.org/docs/get-started/). `uv run` puts the
# project venv on PATH so Quarto executes notebooks with the right Python.
docs:
	cd notebooks && uv run quarto render

clean:
	rm -rf .ruff_cache .pytest_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name .ipynb_checkpoints -exec rm -rf {} + 2>/dev/null || true
