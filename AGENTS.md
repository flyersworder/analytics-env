# AGENTS.md

Instructions for coding agents working in this repository. Humans: start with `README.md`.

## What this is

A GitHub template for analytics projects: Jupyter notebooks for data analysis, SQL on DuckDB, and LLM workflows (text-to-SQL, RAG, batch structured extraction), and an analytics agent that answers questions about the files in `data/` and keeps notes, with shared helpers in `src/analytics_env/`.

## Commands

```bash
make setup   # uv sync --extra llm --extra agent --extra dev, then install git hooks (prek)
make agent   # chat with the analyst in a VM; it saves notes and notebooks to a branch (needs a model key in .env)
make query-agent  # chat with the query-only agent about data/ (needs a model key in .env)
make lint    # every git hook on every file; identical to CI
make format  # ruff fix + format
make sync-hooks  # set git hook versions to those in uv.lock
make test    # pytest, including running the notebooks (needs network for sample data)
uv run pytest -m "not notebooks"   # fast tests only
```

Before finishing any change, run `make lint` and `make test`. Both must pass.

## Layout

- `src/analytics_env/`: reusable code, imported by notebooks; covered by tests in `tests/`
  - `llm.py`: `get_chat_model()`, `get_embeddings()`, `structured()`
  - `sql.py`: `connect_readonly()`, `describe_schema()`, `run_select()`
  - `agent.py`: `build_agent()`, `create()` and `launch()`, the Pydantic AI agent that `make query-agent` opens in Pax; `build_repo_agent()`, the one for `make agent`
  - `repo_agent/`: what `make agent` runs: `launch.py` (a session from start to end), `workcopy.py` (the copy the agent works on), `vm.py`, `save.py` (from the copy to a branch)
  - `knowledge.py`: loads the guide and notes for the agent
- `knowledge/`: `guide.md` tells the `make agent` analyst how to work; the other files are its notes
- `notebooks/`: committed without outputs (the `nbstripout` hook strips them)
- `scripts/`: standalone scripts
- `tests/`: pytest; `notebook_fakes.py` holds the stand-in LLMs used to run notebooks in CI
- `data/`: local data, gitignored; never commit data or PDFs

## Conventions

**Dependencies.** Use uv; don't hand-edit `uv.lock`. Add core packages with `uv add <pkg>`, optional ones with `uv add --optional <llm|agent|pdf|dev> <pkg>`. The `pdf` extra pulls in PyTorch (several GB), so keep it optional. When you bump ruff, sqlfluff, sqlnbfmt or nbstripout in `uv.lock`, run `make sync-hooks` to set the matching `rev:` in `.pre-commit-config.yaml`: CI lints through the hooks, and `tests/test_hook_versions.py` fails until they match.

**LLM code.**
- Get models only through `analytics_env.llm`: `get_chat_model()` and `get_embeddings()`. They read `LLM_MODEL` / `EMBEDDING_MODEL` (`provider:model`, e.g. `anthropic:claude-opus-5-5`, `openrouter:anthropic/claude-opus-5.5`). Don't construct provider classes or hard-code models in notebooks.
- Get structured output with `structured(llm, Schema)`, not `llm.with_structured_output(Schema)`. `structured()` uses each provider's native JSON-schema mode. LangChain's default uses a tool call instead. Through OpenRouter that call is forced, which current Claude models reject with a 400 error. Through Anthropic it isn't forced for those models, so the model may answer without calling the tool and parsing fails.
- Read a reply's text with `.text` or `StrOutputParser`, not `.content`: Claude replies can also contain thinking blocks.
- Going through these helpers also lets the notebook tests swap in stand-in models. A notebook that bypasses them will call a real API in CI and fail.

**Analytics agent.**
- `agent.py` uses Pydantic AI, not LangChain; the `analytics_env.llm` rules above are for the notebooks. It reads the same `LLM_MODEL`, translated by `resolve_model()`.
- The query-only agent's tools are its safety boundary. Never give it shell, file or code-execution tools (such as the Harness's `Coder`): they would bypass `run_select()`.
- The repo agent (`build_repo_agent()`) has those tools only because its sandbox is a VM. Never run it without one.
- `repo_agent/save.py` handles files the agent wrote, on the user's machine and before any review. Never run them, follow their links or use git inside the copy, and save only once the VM is gone. Only plainly named files directly in `knowledge/` and `notebooks/analyses/` may reach the branch; anything else goes into a zip file.
- When a tool fails in a way the model can fix, raise `ModelRetry`. Give each call its own `con.cursor()`: tools run in parallel threads.
- Test it in `tests/test_agent.py` with a scripted `FunctionModel`, never a real API.

**SQL.**
- Run model-written SQL only with `run_select()` on a `connect_readonly()` connection. It allows a single `SELECT` and blocks file and network access. Never pass model output to `con.execute()` or a `%%sql` cell.
- Format: DuckDB dialect, uppercase keywords (see `.sqlfluff`). The hooks reformat `%%sql` cells and `.sql` files on commit.

**Notebooks.**
- Every notebook in `notebooks/` must run top to bottom in `tests/test_notebooks_execute.py`. If one needs data that isn't in the repo, add it to `NEEDS_PRIVATE_DATA` there and explain in the notebook how to get the data.
- Sample data comes from `seaborn.load_dataset(...)`.
- Code you'd reuse across notebooks goes in `src/analytics_env/`, with tests.

**Secrets.** API keys live in `.env` (gitignored); document new variables in `.env.example`. Never print or commit keys.
