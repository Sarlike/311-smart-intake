"""Tests never call a real LLM, even if the developer has keys in .env."""
import pytest


@pytest.fixture(autouse=True)
def _no_llm_keys(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setenv("INTAKE_DISABLE_LLM", "1")
