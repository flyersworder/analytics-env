"""Model selection and structured output setup (no network calls)."""

import pytest
from pydantic import BaseModel

from analytics_env.llm import (
    DEFAULT_LLM_MODEL,
    get_chat_model,
    get_embeddings,
    structured,
)


@pytest.fixture(autouse=True)
def fake_keys(monkeypatch):
    for key in (
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY",
    ):
        monkeypatch.setenv(key, "test-key")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)


def test_default_model():
    llm = get_chat_model()
    assert type(llm).__name__ == "ChatAnthropic"
    assert llm.model == DEFAULT_LLM_MODEL.split(":", 1)[1]


def test_env_overrides_default(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "ollama:llama3.2")
    assert type(get_chat_model()).__name__ == "ChatOllama"


def test_argument_overrides_env(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "ollama:llama3.2")
    assert type(get_chat_model("google_genai:gemini-3.8-flash")).__name__ == (
        "ChatGoogleGenerativeAI"
    )


def test_embeddings_env(monkeypatch):
    monkeypatch.setenv("EMBEDDING_MODEL", "ollama:nomic-embed-text")
    assert type(get_embeddings()).__name__ == "OllamaEmbeddings"


def test_structured_uses_native_output_format_on_anthropic():
    """LangChain's default uses a tool call that current Claude models either
    reject (forced) or may skip (not forced); native structured output is
    reliable."""

    class Answer(BaseModel):
        value: str

    chain = structured(get_chat_model(), Answer)
    bound = chain.first  # the model with its output settings bound
    assert "output_config" in bound.kwargs
    assert "tool_choice" not in bound.kwargs


def test_openrouter_chat_model():
    llm = get_chat_model("openrouter:anthropic/claude-opus-5.5")
    assert type(llm).__name__ == "ChatOpenRouter"


def test_openrouter_structured_output_is_not_forced_tool_call():
    class Answer(BaseModel):
        value: str

    bound = structured(get_chat_model("openrouter:anthropic/claude-opus-5.5"), Answer)
    assert "tool_choice" not in bound.first.kwargs


def test_openrouter_embeddings_use_openai_compatible_endpoint():
    emb = get_embeddings("openrouter:openai/text-embedding-3-small")
    assert type(emb).__name__ == "OpenAIEmbeddings"
    assert emb.openai_api_base == "https://openrouter.ai/api/v1"
    assert emb.model == "openai/text-embedding-3-small"
    assert emb.check_embedding_ctx_length is False
