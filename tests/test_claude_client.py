"""Tests for claude_client.py."""
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

# Pre-mock the SDK so the module imports without it installed and never calls the API
sys.modules.setdefault("anthropic", MagicMock())

# Evict any stale mock of the module under test from a previous test file
sys.modules.pop("claude_client", None)

import pytest  # noqa: E402

import claude_client  # noqa: E402


def _text(text):
    return SimpleNamespace(type="text", text=text)


def _response(*blocks, stop_reason="end_turn", stop_details=None):
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason, stop_details=stop_details)


@pytest.fixture
def client(monkeypatch):
    fake = MagicMock()
    fake.messages.create.return_value = _response(_text("ok"))
    monkeypatch.setitem(claude_client._state, "client", fake)
    yield fake
    claude_client.reset_llm()


def test_initialize_llm_creates_and_stores_client(monkeypatch):
    fake_cls = MagicMock()
    monkeypatch.setattr(claude_client, "anthropic", SimpleNamespace(Anthropic=fake_cls))

    result = claude_client.initialize_llm()

    fake_cls.assert_called_once_with()
    assert result is fake_cls.return_value
    assert claude_client._state["client"] is result
    claude_client.reset_llm()


def test_get_llm_initializes_once(monkeypatch):
    claude_client.reset_llm()
    fake_cls = MagicMock()
    monkeypatch.setattr(claude_client, "anthropic", SimpleNamespace(Anthropic=fake_cls))

    first = claude_client.get_llm()
    second = claude_client.get_llm()

    assert first is second
    fake_cls.assert_called_once_with()
    claude_client.reset_llm()


def test_reset_llm_clears_singleton(client):
    claude_client.reset_llm()
    assert claude_client._state["client"] is None


def test_generate_text_uses_haiku_at_medium_effort(client):
    result = claude_client.generate_text("hello")

    assert result == "ok"
    client.messages.create.assert_called_once_with(
        model="claude-haiku-5-5",
        max_tokens=16000,
        output_config={"effort": "medium"},
        system=claude_client.anthropic.omit,
        messages=[{"role": "user", "content": "hello"}],
    )


def test_generate_text_passes_system_prompt(client):
    claude_client.generate_text("hello", system="be brief")

    assert client.messages.create.call_args.kwargs["system"] == "be brief"


def test_generate_text_keeps_only_text_blocks(client):
    thinking = SimpleNamespace(type="thinking", thinking="")
    client.messages.create.return_value = _response(thinking, _text("a"), _text("b"))

    assert claude_client.generate_text("hello") == "ab"


@pytest.mark.parametrize("prompt", ["", "   "])
def test_generate_text_rejects_empty_prompt(client, prompt):
    with pytest.raises(ValueError):
        claude_client.generate_text(prompt)
    client.messages.create.assert_not_called()


def test_generate_text_raises_on_refusal(client):
    client.messages.create.return_value = _response(
        stop_reason="refusal", stop_details=SimpleNamespace(category="cyber")
    )

    with pytest.raises(claude_client.ClaudeRefusalError, match="cyber"):
        claude_client.generate_text("hello")


def test_summarize_mentions_word_count(monkeypatch):
    fake = MagicMock(return_value="summary")
    monkeypatch.setattr(claude_client, "generate_text", fake)

    assert claude_client.summarize("some text", max_words=50) == "summary"
    prompt = fake.call_args.args[0]
    assert "50 words" in prompt
    assert prompt.endswith("some text")


def test_summarize_rejects_empty_text():
    with pytest.raises(ValueError):
        claude_client.summarize("  ")


def test_rerank_passages_orders_by_model_answer(monkeypatch):
    monkeypatch.setattr(claude_client, "generate_text", MagicMock(return_value="3,1"))

    result = claude_client.rerank_passages("q", ["a", "b", "c"])

    assert result == ["c", "a", "b"]


def test_rerank_passages_falls_back_on_unparsable_answer(monkeypatch):
    monkeypatch.setattr(claude_client, "generate_text", MagicMock(return_value="not numbers"))

    assert claude_client.rerank_passages("q", ["a", "b"]) == ["a", "b"]


def test_rerank_passages_empty_list_skips_model(monkeypatch):
    fake = MagicMock()
    monkeypatch.setattr(claude_client, "generate_text", fake)

    assert claude_client.rerank_passages("q", []) == []
    fake.assert_not_called()
