"""LLM clients: fallback order, no keys, and keys never leak into errors."""
import pytest

from intake import llm
from intake.llm import FakeClient, FallbackChain, LLMUnavailable, OpenAICompatClient


def test_fallback_uses_second_client_when_first_fails():
    first = FakeClient([LLMUnavailable("quota")], name="gemini")
    second = FakeClient([{"ok": True}], name="groq")
    chain = FallbackChain([first, second])
    assert chain.complete_json("sys", "user") == {"ok": True}
    assert chain.last_used == "groq"
    assert len(first.calls) == 1 and len(second.calls) == 1


def test_all_fail_raises():
    chain = FallbackChain([FakeClient([LLMUnavailable("a")]), FakeClient([LLMUnavailable("b")])])
    with pytest.raises(LLMUnavailable):
        chain.complete_json("sys", "user")


def test_default_chain_none_without_keys(monkeypatch):
    monkeypatch.setattr(llm, "get_secret", lambda name: None)
    assert llm.default_chain() is None


def test_default_chain_orders_gemini_first(monkeypatch):
    monkeypatch.setattr(llm, "get_secret", lambda name: "k-" + name)
    chain = llm.default_chain()
    assert [c.name for c in chain.clients] == ["gemini", "groq"]


def test_error_message_never_contains_key():
    secret = "AIzaSECRETSECRETSECRET"
    client = OpenAICompatClient("gemini", "http://127.0.0.1:9/", secret, "m", timeout=1)
    with pytest.raises(LLMUnavailable) as exc:
        client.complete_json("sys", "user")
    assert secret not in str(exc.value)
    assert secret not in repr(exc.value)
    assert exc.value.__cause__ is None and exc.value.__suppress_context__
