"""Run model-written SQL safely against in-memory DuckDB tables.

Two layers of protection:

1. The connection is locked down after the data is loaded: no file or network
   access, and the setting cannot be turned back on.
2. Only a single SELECT statement is accepted, so nothing can be created,
   modified or dropped.

For a real warehouse, also connect with read-only credentials.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import duckdb

if TYPE_CHECKING:
    import pandas as pd


class UnsafeSQLError(ValueError):
    """Raised when SQL is anything other than a single SELECT statement."""


def connect_readonly(tables: dict[str, pd.DataFrame]) -> duckdb.DuckDBPyConnection:
    """Load DataFrames as tables into a fresh in-memory DuckDB, then lock it down."""
    con = duckdb.connect()
    for name, df in tables.items():
        con.register("_staging", df)
        con.execute(f'CREATE TABLE "{name}" AS SELECT * FROM _staging')
        con.unregister("_staging")
    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")
    return con


def describe_schema(con: duckdb.DuckDBPyConnection) -> str:
    """Describe every table as ``table(column TYPE, ...)``, one per line."""
    rows = con.execute(
        "SELECT table_name, column_name, data_type "
        "FROM information_schema.columns "
        "ORDER BY table_name, ordinal_position"
    ).fetchall()
    tables: dict[str, list[str]] = {}
    for table, column, dtype in rows:
        tables.setdefault(table, []).append(f"{column} {dtype}")
    return "\n".join(f"{t}({', '.join(cols)})" for t, cols in tables.items())


def run_select(con: duckdb.DuckDBPyConnection, sql: str) -> pd.DataFrame:
    """Run ``sql`` if it is exactly one SELECT statement; return the result."""
    statements = duckdb.extract_statements(sql)
    if len(statements) != 1:
        msg = f"Expected exactly one SQL statement, got {len(statements)}."
        raise UnsafeSQLError(msg)
    if statements[0].type != duckdb.StatementType.SELECT:
        msg = f"Only SELECT is allowed, got {statements[0].type.name}."
        raise UnsafeSQLError(msg)
    return con.execute(sql).df()
