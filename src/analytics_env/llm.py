"""Provider-neutral LLM setup.

Pick a model with a ``provider:model`` string, either passed in or read from the
``LLM_MODEL`` / ``EMBEDDING_MODEL`` environment variables (e.g. via ``.env``):

    anthropic:claude-opus-5-5        (needs ANTHROPIC_API_KEY)
    openai:<model>                   (needs OPENAI_API_KEY)
    google_genai:gemini-3.8-flash    (needs GOOGLE_API_KEY)
    ollama:llama3.2                  (local, no key)
    openrouter:anthropic/claude-opus-5.5   (one OPENROUTER_API_KEY for every model)

Requires the ``llm`` extra: ``uv sync --extra llm``.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from langchain_core.embeddings import Embeddings
    from langchain_core.language_models import BaseChatModel
    from langchain_core.runnables import Runnable

DEFAULT_LLM_MODEL = "anthropic:claude-opus-5-5"
DEFAULT_EMBEDDING_MODEL = "openai:text-embedding-3-small"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def get_chat_model(model: str | None = None, **kwargs: Any) -> BaseChatModel:
    """Return a chat model for ``model``, ``$LLM_MODEL``, or the default."""
    from langchain.chat_models import init_chat_model

    return init_chat_model(
        model or os.getenv("LLM_MODEL") or DEFAULT_LLM_MODEL, **kwargs
    )


def get_embeddings(model: str | None = None, **kwargs: Any) -> Embeddings:
    """Return an embedding model for ``model``, ``$EMBEDDING_MODEL``, or the default."""
    model = model or os.getenv("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL
    provider, _, name = model.partition(":")
    if provider == "openrouter":
        # LangChain has no OpenRouter embeddings class, but OpenRouter's endpoint
        # is OpenAI-compatible. Send raw text: only OpenAI accepts token IDs.
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=name,
            base_url=OPENROUTER_BASE_URL,
            api_key=os.environ["OPENROUTER_API_KEY"],
            check_embedding_ctx_length=False,
            **kwargs,
        )

    from langchain.embeddings import init_embeddings

    return init_embeddings(model, **kwargs)


def structured(llm: BaseChatModel, schema: type) -> Runnable:
    """Bind ``schema`` as the model's output format, the same way on every provider.

    ``json_schema`` uses each provider's native structured-output mode. LangChain's
    default (``function_calling``) uses a tool call instead. ChatOpenRouter forces
    that call, which current Claude models reject; ChatAnthropic doesn't force it
    for those models, so the model may answer without calling it.
    """
    return llm.with_structured_output(schema, method="json_schema")
