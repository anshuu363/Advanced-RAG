from pathlib import Path

from advrag.llm.cached import CachedLLM
from advrag.llm.fake import FakeLLM
from advrag.llm.types import LLMRequest, LLMResponse, TokenUsage

ASK = LLMRequest.single("hello", system="be brief", tag="t")


async def test_identical_request_is_served_from_disk_after_a_restart(tmp_path: Path) -> None:
    path = tmp_path / "cache" / "llm.jsonl"
    first = await CachedLLM(FakeLLM(["hi"]), path).complete(ASK)
    inner = FakeLLM(["something else"])
    assert await CachedLLM(inner, path).complete(ASK) == first
    assert inner.calls == []


async def test_any_change_to_the_request_or_model_misses(tmp_path: Path) -> None:
    path = tmp_path / "llm.jsonl"
    await CachedLLM(FakeLLM(), path).complete(ASK)
    inner = FakeLLM()
    await CachedLLM(inner, path).complete(ASK.model_copy(update={"system": "be long"}))
    assert len(inner.calls) == 1
    other = FakeLLM(model="other")
    await CachedLLM(other, path).complete(ASK)
    assert len(other.calls) == 1


async def test_truncated_response_is_not_cached(tmp_path: Path) -> None:
    class Truncating(FakeLLM):
        async def complete(self, request: LLMRequest) -> LLMResponse:
            self.calls.append(request)
            return LLMResponse(text="cut", model="m", usage=TokenUsage(), stop_reason="max_tokens")

    inner = Truncating()
    llm = CachedLLM(inner, tmp_path / "llm.jsonl")
    await llm.complete(ASK)
    await llm.complete(ASK)
    assert len(inner.calls) == 2
