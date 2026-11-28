import pytest

from ragmed.generation.llm_client import LLMError, MissingApiKey, OpenRouterClient

KEY = "sk-test-SECRET-KEY-98765"


class _Delta:
    def __init__(self, c): self.content = c


class _Choice:
    def __init__(self, c, finish=None):
        self.delta = _Delta(c)
        self.finish_reason = finish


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
    usage = {}
    assert list(c.stream([{"role": "user", "content": "hi"}], temperature=0.1, max_tokens=600, usage=usage)) == ["Hel", "lo"]
    assert usage == {"prompt_tokens": 120, "completion_tokens": 7}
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


def test_usage_is_per_call_when_requests_interleave_on_one_client():
    class U:
        def __init__(self, p, c): self.prompt_tokens, self.completion_tokens = p, c

    class SDK:
        def __init__(self): self.chat = self; self.completions = self
        def create(self, **kw):
            who = kw["messages"][0]["content"]
            u = U(1, 2) if who == "A" else U(3, 4)
            return iter([_Chunk("x"), _Chunk("y"), _Chunk(None, u)])

    c = _client(SDK())
    ua, ub = {}, {}
    ga = c.stream([{"role": "user", "content": "A"}], usage=ua)
    gb = c.stream([{"role": "user", "content": "B"}], usage=ub)
    next(ga); next(gb)
    list(gb); list(ga)
    assert ua == {"prompt_tokens": 1, "completion_tokens": 2} and ub == {"prompt_tokens": 3, "completion_tokens": 4}


def test_finish_reason_is_captured_per_call():
    class SDK:
        def __init__(self): self.chat = self; self.completions = self
        def create(self, **kw):
            last = _Chunk("x")
            last.choices = [_Choice("y", finish="length")]
            return iter([_Chunk("x"), last, _Chunk(None, _Usage())])

    usage = {}
    assert list(_client(SDK()).stream([{"role": "user", "content": "hi"}], usage=usage)) == ["x", "y"]
    assert usage["finish_reason"] == "length" and usage["completion_tokens"] == 7


def test_sdk_client_is_reused_across_calls_and_rebuilt_when_key_changes():
    built = []
    def factory(**kw):
        built.append(kw["api_key"])
        return FakeSDK(["a"])
    keys = iter(["k1", "k1", "k2"])
    c = OpenRouterClient("m", "https://x", api_key_provider=lambda: next(keys), client_factory=factory)
    for _ in range(3):
        list(c.stream([{"role": "user", "content": "hi"}]))
    assert built == ["k1", "k2"]
