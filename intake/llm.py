"""LLM access: Gemini first, Groq as backup, both through their OpenAI-compatible APIs.

Errors are re-raised as LLMUnavailable without the original exception attached, so an
API key can never appear in a message, a traceback or a log.
"""
import json
import time
from typing import Protocol

import openai

from intake.config import (
    GEMINI_BASE_URL,
    GEMINI_MODEL,
    GROQ_BASE_URL,
    GROQ_MODEL,
    get_secret,
)


class LLMUnavailable(RuntimeError):
    """No LLM answered (quota, network, bad JSON, no keys)."""


class LLMClient(Protocol):
    name: str

    def complete_json(self, system: str, user: str) -> dict: ...


class OpenAICompatClient:
    def __init__(self, name: str, base_url: str, api_key: str, model: str, timeout: float = 30):
        self.name = name
        self.model = model
        self._client = openai.OpenAI(
            base_url=base_url, api_key=api_key, timeout=timeout, max_retries=1
        )

    def complete_json(self, system: str, user: str) -> dict:
        error = None
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                response_format={"type": "json_object"},
                temperature=0,
            )
            return json.loads(response.choices[0].message.content or "")
        except openai.APIStatusError as exc:
            error = f"{self.name}: HTTP {exc.status_code}"
        except openai.APIError as exc:
            error = f"{self.name}: {type(exc).__name__}"
        except (json.JSONDecodeError, IndexError, AttributeError):
            error = f"{self.name}: response was not valid JSON"
        raise LLMUnavailable(error) from None


class FallbackChain:
    def __init__(self, clients: list[LLMClient]):
        self.clients = clients
        self.last_used: str | None = None

    def complete_json(self, system: str, user: str) -> dict:
        errors = []
        for client in self.clients:
            try:
                result = client.complete_json(system, user)
            except LLMUnavailable as exc:
                errors.append(str(exc))
                continue
            self.last_used = client.name
            return result
        raise LLMUnavailable("; ".join(errors) or "no LLM configured")


def default_chain() -> FallbackChain | None:
    """Gemini then Groq, using whichever keys are configured; None when there are none."""
    clients: list[LLMClient] = []
    if key := get_secret("GEMINI_API_KEY"):
        clients.append(OpenAICompatClient("gemini", GEMINI_BASE_URL, key, GEMINI_MODEL))
    if key := get_secret("GROQ_API_KEY"):
        clients.append(OpenAICompatClient("groq", GROQ_BASE_URL, key, GROQ_MODEL))
    return FallbackChain(clients) if clients else None


class FakeClient:
    """Test double: returns or raises the given responses in order, recording each call."""

    def __init__(self, responses: list, name: str = "fake"):
        self.name = name
        self.responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    def complete_json(self, system: str, user: str) -> dict:
        self.calls.append((system, user))
        if not self.responses:
            raise LLMUnavailable(f"{self.name}: no more responses")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


if __name__ == "__main__":
    # Smoke test: one tiny call per configured provider. Prints no keys or content.
    for name, base, model, secret in [
        ("gemini", GEMINI_BASE_URL, GEMINI_MODEL, "GEMINI_API_KEY"),
        ("groq", GROQ_BASE_URL, GROQ_MODEL, "GROQ_API_KEY"),
    ]:
        key = get_secret(secret)
        if not key:
            print(f"{name}: no key configured")
            continue
        start = time.perf_counter()
        try:
            OpenAICompatClient(name, base, key, model).complete_json(
                'Reply with JSON {"ok": true}.', "ping"
            )
            print(f"{name} ({model}): OK in {time.perf_counter() - start:.1f}s")
        except LLMUnavailable as exc:
            print(f"{exc} after {time.perf_counter() - start:.1f}s")
