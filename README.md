# analytics-env

[![CI](https://github.com/flyersworder/analytics-env/actions/workflows/ci.yml/badge.svg)](https://github.com/flyersworder/analytics-env/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![prek](https://img.shields.io/badge/pre--commit-prek-brightgreen?logo=pre-commit)](https://github.com/j178/prek)
[![Template](https://img.shields.io/badge/use%20this-template-blue?logo=github)](https://github.com/flyersworder/analytics-env/generate)

A standardized analytics environment template with pre-configured tooling for data science, LLM integration, and document processing.

## Features

- **Dependency management** with [uv](https://docs.astral.sh/uv/) and modular dependency groups (core, llm, agent, pdf, dev)
- **Code quality** via [prek](https://github.com/j178/prek) git hooks — ruff (lint + format, `.py` and `.ipynb`), sqlfluff, sqlnbfmt, nbstripout
- **SQL in notebooks** with DuckDB and `%%sql` cells (jupysql), formatted on commit by sqlnbfmt
- **Testing** with pytest: helper unit tests, plus every notebook executed end to end in CI (LLM calls replaced by stand-in models, so no keys or cost)
- **Agent-ready**: `AGENTS.md` gives coding agents (Claude Code, Codex, Cursor, ...) the commands and conventions
- **CI/CD** with GitHub Actions (lint + test on every PR)
- **LLM workflows**: example notebooks for text-to-SQL, RAG data Q&A and batch structured extraction, with any provider (Anthropic, OpenAI, Google, Ollama, OpenRouter)
- **Analytics agent**: `make agent` opens a terminal chat with an analyst that works in a small virtual machine, remembers what you teach it, and saves notes and notebooks to a git branch for you to review
- **Notebook rendering** with Quarto (HTML and PDF with Plotly support)

## Quick Start

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) — `curl -LsSf https://astral.sh/uv/install.sh | sh`
- [prek](https://github.com/j178/prek) — `brew install prek` or `uv tool install prek`
- [Quarto](https://quarto.org/docs/get-started/) — optional, only for `make docs`
- Chrome — needed for static Plotly export (PNG/PDF) via kaleido; without it, run `uv run plotly_get_chrome`

### Setup

```bash
git clone https://github.com/flyersworder/analytics-env.git
cd analytics-env
make setup
```

This installs the core, LLM, agent and dev dependencies and configures git hooks. Use `make setup-all` to add the PDF extra (docling pulls in PyTorch, several GB).

### Verify

```bash
make lint && make test
```

## Project Structure

```
analytics-env/
├── AGENTS.md           # Instructions for coding agents
├── notebooks/          # Jupyter notebooks and Quarto documents
│   └── _quarto.yml     # Quarto rendering config (HTML + PDF)
├── src/analytics_env/  # Reusable helpers imported by the notebooks (tested)
├── scripts/            # Standalone Python scripts
├── tests/              # pytest test suite
├── knowledge/          # The analytics agent's guide and notes
├── data/               # Local data (gitignored)
├── outputs/            # Charts and executed notebooks from the agents (gitignored)
├── pyproject.toml      # Project config, dependencies, tool settings
├── .pre-commit-config.yaml  # Hook definitions (used by prek)
├── .sqlfluff           # SQL linting rules
├── config.yaml         # SQL-in-notebook formatting config for sqlnbfmt
├── Makefile            # Common task runner
└── .env.example        # Required environment variables (copy to .env)
```

## Dependency Groups

Install only what you need:

| Group | Install command | What's included |
|-------|----------------|-----------------|
| **Core** | `uv sync` | pandas, scipy, statsmodels, duckdb, jupysql, plotly (+ kaleido), matplotlib, seaborn, notebook |
| **LLM** | `uv sync --extra llm` | LangChain with the Anthropic, OpenAI, Google, Ollama and OpenRouter integrations |
| **Agent** | `uv sync --extra agent` | [Pax](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_pax) and Pydantic AI, for `make agent` and `make query-agent` |
| **PDF** | `uv sync --extra pdf` | docling, pdfplumber, pymupdf4llm |
| **Dev** | `uv sync --extra dev` | ruff, pytest, sqlfluff, sqlnbfmt, nbstripout |
| **All** | `uv sync --all-extras` | Everything above |

## SQL Notebook

[sql_analysis.ipynb](notebooks/sql_analysis.ipynb) shows DuckDB with `%%sql` cells: aggregates, CTEs and window functions, saving a query result as a DataFrame for a chart, and querying a Parquet file in place.

## Analytics Agent

Put CSV or Parquet files in `data/`, set `LLM_MODEL` and its key in `.env` (see [Choosing a model](#choosing-a-model)), then commit your work and run:

```bash
make agent
```

This opens a chat in [Pax](https://github.com/pydantic/pydantic-ai/tree/main/src/pydantic_ai_pax), Pydantic AI's terminal interface. The first start downloads about 700 MB of Linux packages, and so does the first start after `uv.lock` changes.

1. **Ask.** The agent works on a copy of your last commit, with pandas, DuckDB and the other core packages. It can't install more; add them yourself with `uv add`.
2. **Correct it**, and ask it to note what it learned: "2021 is the last complete year. Note that." Ask for a notebook if you want to keep an analysis.
3. **Leave with `/exit`.** Its notes and notebooks are saved to a new branch such as `agent/2026-12-30-ev-share`. Your own branch and files stay as they are, and nothing is pushed. If you close the terminal instead, the next `make agent` saves the work.
4. **Review and merge** with the commands it prints. The next session starts with the notes you merged.

Only notes (`knowledge/*.md`) and notebooks (`notebooks/analyses/*.ipynb`) reach the branch. Notebooks go there without their outputs; the versions with charts and tables are in `outputs/sessions/`. If the agent changed or made anything else, you find it in a zip file there (up to 2 GB per session; links and git files are left out). `knowledge/` must be a real folder, not a link or a submodule.

**Check the notes before you merge them.** Later sessions rely on them, so a wrong figure in a note can turn up in later answers. Read a notebook's code before you run it. Notes and notebook text can also contain figures from your data, so look before you push to a public repo.

The virtual machine has no network access, can only read `data/`, and can't see your `.env` or other files. It needs a Mac with Apple Silicon, or Linux with KVM (not tested yet).

### Query-only agent

`make query-agent` works on any machine and keeps no notes. Each file in `data/` becomes a table. The agent writes DuckDB SQL to answer your questions, fixes its own errors, and saves interactive charts to `outputs/charts/`. For a single answer without the chat:

```bash
uv run pydantic-ai-pax --agent analytics_env.agent:launch -p "Which country has the most patents?"
```

It has two tools, `query` and `chart`. Both accept only a single `SELECT` on an in-memory copy of your data, so it can't change your files, read others or run commands. To add a tool, write a function in [`agent.py`](src/analytics_env/agent.py) and list it in `build_agent()`.

### Privacy

Whatever either agent reads from your data is sent to your model provider, so don't use a cloud model on data that must stay local; use Ollama instead. Pax also saves your conversations on your machine.

Running `pax` by itself starts Pax's general coding agent, which has file and shell access to your machine.

## LLM Workflows

Three example notebooks for LLM-driven analytics. All use the same helper, `analytics_env.llm`, so switching provider is a one-line change in `.env`.

| Notebook | Pattern | What it demonstrates |
|----------|---------|---------------------|
| [llm_text_to_sql.ipynb](notebooks/llm_text_to_sql.ipynb) | Text-to-SQL | Ask in English; the model writes DuckDB SQL that runs read-only, and fixes its own errors |
| [llm_data_qa_rag.ipynb](notebooks/llm_data_qa_rag.ipynb) | Data Q&A with RAG | Retrieve the relevant data-dictionary entries and ground answers in them |
| [llm_automated_pipeline.ipynb](notebooks/llm_automated_pipeline.ipynb) | Batch pipeline | Typed, structured output (Pydantic) over many rows of text, collected into a DataFrame |

### Choosing a model

Set the model in `.env` as `provider:model` (see `.env.example`):

```bash
LLM_MODEL=anthropic:claude-opus-5-5          # default
EMBEDDING_MODEL=openai:text-embedding-3-small  # default (used by the RAG notebook)
```

| Provider | Prefix | Key in `.env` |
|----------|--------|---------------|
| Anthropic | `anthropic:` | `ANTHROPIC_API_KEY` |
| OpenAI | `openai:` | `OPENAI_API_KEY` |
| Google | `google_genai:` | `GOOGLE_API_KEY` |
| Ollama | `ollama:` | none (local): [install Ollama](https://ollama.com), then `ollama pull llama3.2` |
| [OpenRouter](https://openrouter.ai) | `openrouter:` | `OPENROUTER_API_KEY`: one key for every provider, e.g. `openrouter:anthropic/claude-opus-5.5` (chat) and `openrouter:openai/text-embedding-3-small` (embeddings) |

Anthropic has no embedding models, so pair a Claude `LLM_MODEL` with an OpenAI, Google, Ollama or OpenRouter `EMBEDDING_MODEL`.

### Shared helpers (`src/analytics_env/`)

| Module | What it does |
|--------|--------------|
| `llm.py` | `get_chat_model()`, `get_embeddings()` and `structured()`, which requests native structured output the same way on every provider |
| `agent.py` | The two agents: the query-only one with its tools and data loading, and the one that works in a VM |
| `repo_agent/` | What `make agent` runs: the copy of the repo, the VM, and saving the work to a branch |
| `sql.py` | Loads DataFrames into a locked-down DuckDB (no file or network access) and runs only single `SELECT` statements |

### Local Models with Ollama

For fully offline operation, use [Ollama](https://ollama.com) as both LLM and embedding provider:

- **Embeddings** (`nomic-embed-text`): ~2GB RAM, runs on CPU
- **Generation** (`llama3.2`, `mistral`): 8GB+ RAM recommended, GPU significantly improves speed
- Cloud providers are recommended for production workloads

## Development Workflow

### Environment variables

```bash
cp .env.example .env
# Fill in your API keys
```

### Git hooks

Hooks run automatically on commit via prek. To run manually:

```bash
prek run --all-files
```

### Linting and formatting

```bash
make lint     # Run every git hook on all files (same as CI)
make format   # Auto-fix with ruff (lint fixes + formatting)
```

### Testing

```bash
make test                          # everything, including running every notebook
uv run pytest -m "not notebooks"   # fast unit tests only
```

`tests/test_notebooks_execute.py` runs each notebook top to bottom. LLM calls are swapped for stand-in models (`tests/notebook_fakes.py`), so this needs no API keys, but it does need network access for the seaborn sample datasets. A notebook that needs data not in the repo goes in `NEEDS_PRIVATE_DATA` in that file.

### Rendering notebooks

```bash
make docs     # Render via Quarto
```

## Makefile Targets

| Target | Description |
|--------|-------------|
| `make setup` | Install core + LLM + agent + dev deps and git hooks |
| `make setup-all` | Same, plus the PDF extra |
| `make agent` | Chat with the analyst in a VM; it saves notes and notebooks to a branch |
| `make query-agent` | Chat with the query-only agent about the files in `data/` |
| `make lint` | Run all git hooks on all files (same as CI) |
| `make format` | Auto-fix code style |
| `make sync-hooks` | Set git hook versions to those in `uv.lock` (run when a Dependabot PR fails `test_hook_versions.py`) |
| `make test` | Run pytest, including executing every notebook |
| `make docs` | Render notebooks with Quarto (needs Quarto installed) |
| `make clean` | Remove caches and build artifacts |
