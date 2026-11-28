"""OpenRouter client (OpenAI-compatible). The key is read lazily from the
environment and never stored on the instance, logged, or put in error text."""
from __future__ import annotations

import hashlib
import threading
from typing import Callable, Iterator

from ..config import get_api_key


class MissingApiKey(RuntimeError):
    pass


class LLMError(RuntimeError):
    pass


class OpenRouterClient:
    def __init__(self, model: str, base_url: str, api_key_provider: Callable[[], str | None] = get_api_key,
                 client_factory: Callable[..., object] | None = None):
        self.model, self.base_url = model, base_url
        self._provider = api_key_provider
        self._factory = client_factory
        self._sdk = None
        self._sdk_digest: str | None = None  # digest only: the raw key is never kept on the instance
        self._sdk_lock = threading.Lock()

    def __repr__(self) -> str:
        return f"OpenRouterClient(model={self.model!r}, base_url={self.base_url!r})"

    def configured(self) -> bool:
        return bool(self._provider())

    def _make(self, key: str):
        """One pooled SDK client reused across requests (keeps the TLS connection alive);
        rebuilt only if the key changes."""
        digest = hashlib.sha256(key.encode()).hexdigest()
        with self._sdk_lock:
            if self._sdk is None or self._sdk_digest != digest:
                if self._factory:
                    self._sdk = self._factory(api_key=key, base_url=self.base_url)
                else:
                    from openai import OpenAI
                    self._sdk = OpenAI(api_key=key, base_url=self.base_url, timeout=60.0, max_retries=1)
                self._sdk_digest = digest
            return self._sdk

    def stream(self, messages: list[dict], temperature: float = 0.1, max_tokens: int = 600,
               usage: dict | None = None) -> Iterator[str]:
        key = self._provider()
        if not key:
            raise MissingApiKey("OPENROUTER_API_KEY is not set; add it to .env (retrieval still works).")
        try:
            client = self._make(key)
            resp = client.chat.completions.create(
                model=self.model, messages=messages, temperature=temperature, max_tokens=max_tokens,
                stream=True, stream_options={"include_usage": True})
            for chunk in resp:
                u = getattr(chunk, "usage", None)
                if u is not None and usage is not None:
                    usage["prompt_tokens"] = getattr(u, "prompt_tokens", None)
                    usage["completion_tokens"] = getattr(u, "completion_tokens", None)
                for choice in getattr(chunk, "choices", None) or []:
                    reason = getattr(choice, "finish_reason", None)
                    if reason and usage is not None:
                        usage["finish_reason"] = reason
                    text = getattr(choice.delta, "content", None)
                    if text:
                        yield text
        except MissingApiKey:
            raise
        except Exception as exc:  # never let provider text carry the key out
            msg = str(exc).replace(key, "[REDACTED]")
            raise LLMError(f"{type(exc).__name__}: {msg[:300]}") from None
