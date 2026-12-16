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
    for key in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY"):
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
    """Forced tool calls (LangChain's Anthropic default) are rejected by current
    Claude models; native structured output must be used instead."""

    class Answer(BaseModel):
        value: str

    chain = structured(get_chat_model(), Answer)
    bound = chain.first  # the model with its output settings bound
    assert "output_config" in bound.kwargs
    assert "tool_choice" not in bound.kwargs
