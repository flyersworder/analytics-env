"""The SQL guard is what makes model-written SQL safe to run, so test it hard."""

import pandas as pd
import pytest

from analytics_env.sql import (
    UnsafeSQLError,
    connect_readonly,
    describe_schema,
    run_select,
)


@pytest.fixture
def con():
    df = pd.DataFrame({"day": ["Thu", "Fri", "Fri"], "tip": [1.0, 2.0, 3.0]})
    return connect_readonly({"tips": df})


def test_select_returns_dataframe(con):
    result = run_select(con, "SELECT day, SUM(tip) AS total FROM tips GROUP BY day")
    assert set(result["day"]) == {"Thu", "Fri"}


def test_cte_and_trailing_semicolon_allowed(con):
    sql = "WITH t AS (SELECT * FROM tips) SELECT COUNT(*) AS n FROM t;"
    assert run_select(con, sql)["n"].iloc[0] == 3


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE tips",
        "DELETE FROM tips",
        "INSERT INTO tips VALUES ('Sat', 4.0)",
        "UPDATE tips SET tip = 0",
        "CREATE TABLE x AS SELECT 1",
        "COPY tips TO 'out.csv'",
        "ATTACH 'other.db'",
        "SET enable_external_access = true",
        "INSTALL httpfs",
    ],
)
def test_non_select_rejected(con, sql):
    with pytest.raises(UnsafeSQLError):
        run_select(con, sql)


def test_multiple_statements_rejected(con):
    with pytest.raises(UnsafeSQLError):
        run_select(con, "SELECT 1; DROP TABLE tips")


def test_select_cannot_read_files(con, tmp_path):
    secret = tmp_path / "secret.csv"
    secret.write_text("password\nhunter2\n")
    with pytest.raises(Exception, match="(?i)permission|disabled"):
        run_select(con, f"SELECT * FROM read_csv('{secret}')")


def test_table_survives_rejected_statement(con):
    with pytest.raises(UnsafeSQLError):
        run_select(con, "DROP TABLE tips")
    assert run_select(con, "SELECT COUNT(*) AS n FROM tips")["n"].iloc[0] == 3


def test_describe_schema(con):
    assert describe_schema(con) == "tips(day VARCHAR, tip DOUBLE)"
