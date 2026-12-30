"""The analytics agent: real tools and DuckDB, with a scripted model (no network)."""

import duckdb
import pandas as pd
import pytest
from pydantic_ai import ModelResponse, TextPart, ToolCallPart, models
from pydantic_ai.models.function import FunctionModel

from analytics_env.agent import (
    AnalyticsDeps,
    build_agent,
    create,
    launch,
    load_tables,
    resolve_model,
)
from analytics_env.sql import connect_readonly


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)


@pytest.fixture
def deps(tmp_path):
    tips = pd.DataFrame({"day": ["Sat", "Sun", "Sun"], "tip": [1.0, 2.0, 4.0]})
    big = pd.DataFrame({"n": range(500)})
    con = connect_readonly({"tips": tips, "big": big})
    return AnalyticsDeps(con=con, chart_dir=tmp_path / "charts")


def run_tools(deps, *turns):
    """Run the agent with a model that makes ``turns`` of tool calls, then stops.

    Each turn is a list of ``(tool_name, args)``. Returns every tool result (or
    retry message) the model was sent, and the instructions it saw.
    """
    sent, instructions = [], []

    def scripted(messages, info):
        instructions.append(info.instructions)
        turn = sum(isinstance(m, ModelResponse) for m in messages)
        if turn:
            sent.extend(p.content for p in messages[-1].parts)
        if turn < len(turns):
            return ModelResponse(
                parts=[ToolCallPart(name, args) for name, args in turns[turn]]
            )
        return ModelResponse(parts=[TextPart("done")])

    agent = build_agent(FunctionModel(scripted))
    assert agent.run_sync("go", deps=deps).output == "done"
    return sent, instructions[0]


def test_model_is_told_the_schema(deps):
    _, instructions = run_tools(deps)
    assert "tips(day VARCHAR, tip DOUBLE)" in instructions


def test_query_returns_rows(deps):
    sql = "SELECT day, AVG(tip) AS avg_tip FROM tips GROUP BY day ORDER BY day"
    (result,), _ = run_tools(deps, [("query", {"sql": sql})])
    assert "Sat,1.0" in result
    assert "Sun,3.0" in result


def test_query_says_when_rows_are_cut_off(deps):
    """Otherwise the model would treat a partial result as the whole answer."""
    (result,), _ = run_tools(deps, [("query", {"sql": "SELECT n FROM big ORDER BY n"})])
    assert "500 rows" in result
    assert "\n499\n" not in result


def test_unsafe_sql_is_refused_and_the_model_can_recover(deps):
    (refusal, result), _ = run_tools(
        deps,
        [("query", {"sql": "DROP TABLE tips"})],
        [("query", {"sql": "SELECT COUNT(*) AS n FROM tips"})],
    )
    assert "Only SELECT is allowed" in refusal
    assert "3" in result


def test_agent_cannot_read_files(deps, tmp_path):
    secret = tmp_path / "secret.csv"
    secret.write_text("password\nhunter2\n")
    (result,), _ = run_tools(
        deps, [("query", {"sql": f"SELECT * FROM read_csv('{secret}')"})]
    )
    assert "hunter2" not in result
    assert "Permission Error" in result


def test_sql_error_goes_back_to_the_model(deps):
    (error,), _ = run_tools(deps, [("query", {"sql": "SELECT dayy FROM tips"})])
    assert "dayy" in error


def test_parallel_queries_do_not_mix_up_results(deps):
    """Tools run in threads, and one DuckDB connection isn't safe to share."""
    calls = [("query", {"sql": f"SELECT {i} AS n FROM big"}) for i in range(20)]
    results, _ = run_tools(deps, calls)
    assert [r.splitlines()[1] for r in results] == [str(i) for i in range(20)]


BAR = {
    "sql": "SELECT day, SUM(tip) AS total FROM tips GROUP BY day",
    "kind": "bar",
    "x": "day",
    "y": "total",
    "title": "Tips / day: ../../total",
}


def test_chart_is_saved_inside_the_chart_folder(deps):
    (message,), _ = run_tools(deps, [("chart", BAR)])
    (chart,) = deps.chart_dir.glob("*.html")
    assert str(chart) in message
    assert "Sun" in chart.read_text(encoding="utf-8")


def test_charts_with_the_same_title_are_both_kept(deps):
    run_tools(deps, [("chart", BAR)], [("chart", BAR)])
    assert len(list(deps.chart_dir.glob("*.html"))) == 2


def test_chart_with_unknown_column_goes_back_to_the_model(deps):
    (error,), _ = run_tools(deps, [("chart", {**BAR, "y": "nope"})])
    assert "nope" in error
    assert not list(deps.chart_dir.glob("*.html"))


def test_load_tables_reads_csv_and_parquet(tmp_path):
    (tmp_path / "ev-sales 2024.csv").write_text("country,units\nDE,5\n")
    df = pd.DataFrame({"a": [1, 2]})
    duckdb.from_df(df).write_parquet(str(tmp_path / "nums.parquet"))
    (tmp_path / "notes.txt").write_text("ignored")
    tables = load_tables(tmp_path)
    assert set(tables) == {"ev_sales_2024", "nums"}
    assert tables["ev_sales_2024"]["units"].tolist() == [5]
    assert tables["nums"]["a"].tolist() == [1, 2]


def test_files_that_would_share_a_table_name_are_rejected(tmp_path):
    (tmp_path / "a-b.csv").write_text("x\n1\n")
    (tmp_path / "a_b.csv").write_text("x\n2\n")
    with pytest.raises(ValueError, match="a_b"):
        load_tables(tmp_path)


def test_create_uses_the_data_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "sales.csv").write_text("region,amount\nEU,7\n")
    _, deps = create()
    assert deps.con.sql("SELECT amount FROM sales").fetchall() == [(7,)]


def test_create_without_data_says_what_to_do(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match=r"CSV or Parquet.*data"):
        create()


@pytest.mark.parametrize(
    ("files", "message"),
    [
        ({}, "No CSV or Parquet files"),
        ({"a-b.csv": "x\n1\n", "a_b.csv": "x\n2\n"}, "rename one"),
    ],
)
def test_launch_exits_with_the_reason(tmp_path, monkeypatch, files, message):
    """Pax hides the text of ordinary exceptions, so `make agent` would not say why."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    for name, text in files.items():
        (tmp_path / "data" / name).write_text(text)
    with pytest.raises(SystemExit, match=message):
        launch()


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        (None, "anthropic:claude-opus-5-5"),
        ("google_genai:gemini-3.8-flash", "google:gemini-3.8-flash"),
        (
            "openrouter:anthropic/claude-opus-5.5",
            "openrouter:anthropic/claude-opus-5.5",
        ),
    ],
)
def test_llm_model_works_for_pydantic_ai(monkeypatch, configured, expected):
    if configured:
        monkeypatch.setenv("LLM_MODEL", configured)
    assert resolve_model() == expected


def test_ollama_needs_no_extra_setup(monkeypatch):
    """LangChain defaults to the local server; Pydantic AI needs the URL set."""
    monkeypatch.setenv("LLM_MODEL", "ollama:llama3.2")
    model = models.infer_model(resolve_model())
    assert "localhost:11434" in str(model.base_url)
