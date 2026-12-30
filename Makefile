.PHONY: setup setup-all agent query-agent lint format sync-hooks test docs clean

# Core + LLM + agent + dev tooling. The pdf extra pulls in docling/torch (several GB),
# so it is opt-in via `make setup-all`.
setup:
	uv sync --extra llm --extra agent --extra dev
	prek install

setup-all:
	uv sync --all-extras
	prek install

# Chat with an analyst that works on a copy of this repo in a VM, and saves its notes
# and notebooks to a git branch.
agent:
	uv run --extra agent python -m analytics_env.repo_agent.launch

# Chat with the agent that can only query the files in data/. Uses the long command
# name because macOS ships an unrelated `pax`.
query-agent:
	uv run --extra agent pydantic-ai-pax --agent analytics_env.agent:launch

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
