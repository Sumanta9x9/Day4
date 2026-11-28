import pytest

from ragmed.generation.llm_client import LLMError, MissingApiKey, OpenRouterClient

KEY = "sk-test-SECRET-KEY-98765"


class _Delta:
    def __init__(self, c): self.content = c


class _Choice:
    def __init__(self, c): self.delta = _Delta(c)


class _Chunk:
    def __init__(self, c=None, usage=None):
        self.choices = [_Choice(c)] if c is not None else []
        self.usage = usage


class _Usage:
    prompt_tokens, completion_tokens = 120, 7


class FakeSDK:
    def __init__(self, tokens=None, error=None):
        self.tokens, self.error, self.calls = tokens or [], error, []
        self.chat = self
        self.completions = self

    def create(self, **kw):
        self.calls.append(kw)
        if self.error:
            raise self.error
        return iter([_Chunk(t) for t in self.tokens] + [_Chunk(None, _Usage())])


def _client(sdk, key=KEY):
    return OpenRouterClient("anthropic/claude-sonnet-5.5", "https://openrouter.ai/api/v1",
                            api_key_provider=lambda: key, client_factory=lambda **kw: sdk)


def test_streams_tokens_and_captures_usage_and_params():
    sdk = FakeSDK(["Hel", "lo"])
    c = _client(sdk)
    assert list(c.stream([{"role": "user", "content": "hi"}], temperature=0.1, max_tokens=600)) == ["Hel", "lo"]
    assert c.last_usage == (120, 7)
    assert sdk.calls[0]["model"] == "anthropic/claude-sonnet-5.5" and sdk.calls[0]["temperature"] == 0.1
    assert sdk.calls[0]["max_tokens"] == 600 and sdk.calls[0]["stream"] is True


def test_missing_key_raises_clear_error_without_calling_sdk():
    sdk = FakeSDK(["x"])
    with pytest.raises(MissingApiKey) as e:
        list(_client(sdk, key=None).stream([{"role": "user", "content": "hi"}]))
    assert "OPENROUTER_API_KEY" in str(e.value) and sdk.calls == []


def test_sdk_error_is_wrapped_and_key_never_leaks():
    sdk = FakeSDK(error=RuntimeError(f"401 unauthorized for key {KEY}"))
    c = _client(sdk)
    with pytest.raises(LLMError) as e:
        list(c.stream([{"role": "user", "content": "hi"}]))
    assert KEY not in str(e.value) and KEY not in repr(c)
