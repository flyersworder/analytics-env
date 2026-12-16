"""Stand-in models so notebooks can run in CI with no network and no cost.

``install()`` swaps the factories in ``analytics_env.llm`` for fakes. It must
run before a notebook imports them, so the notebook test prepends a cell that
calls it. Everything else in the notebook (DuckDB, pandas, charts, LangChain
chains) runs for real.
"""

import itertools
import typing

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import FakeListChatModel
from langchain_core.runnables import RunnableLambda

# Valid against the seaborn `tips` table and returns the columns the
# text-to-SQL notebook charts (day, time, avg_tip_pct).
GOOD_SQL = (
    "SELECT day, time, ROUND(AVG(tip / total_bill) * 100, 2) AS avg_tip_pct "
    "FROM tips GROUP BY day, time ORDER BY avg_tip_pct DESC"
)
BAD_SQL = "SELECT dayy FROM tips"


def _fake_value(annotation):
    """A plausible value for a Pydantic field annotation."""
    origin = typing.get_origin(annotation)
    if origin is typing.Literal:
        return typing.get_args(annotation)[0]
    if origin is list or annotation is list:
        return ["stand-in"]
    if annotation in (int, float):
        return annotation(0)
    if annotation is bool:
        return False
    return "stand-in"


def _fake_structured(_llm, schema):
    # The first SQL reply is malformed and the second is bad SQL, so the
    # text-to-SQL notebook's retry loop is exercised on both failure paths.
    sql_replies = itertools.chain([None, BAD_SQL], itertools.repeat(GOOD_SQL))

    def respond(_inputs):
        if "sql" in schema.model_fields:
            sql = next(sql_replies)
            if sql is None:
                msg = "Invalid json output (stand-in model)"
                raise OutputParserException(msg)
            return schema(reasoning="(stand-in model)", sql=sql)
        return schema(
            **{
                name: _fake_value(field.annotation)
                for name, field in schema.model_fields.items()
            }
        )

    return RunnableLambda(respond)


def install():
    from analytics_env import llm

    llm.get_chat_model = lambda *_a, **_k: FakeListChatModel(
        responses=["(stand-in answer)"] * 100
    )
    llm.get_embeddings = lambda *_a, **_k: DeterministicFakeEmbedding(size=64)
    llm.structured = _fake_structured
