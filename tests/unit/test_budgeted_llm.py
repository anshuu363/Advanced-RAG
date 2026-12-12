import asyncio
from pathlib import Path

import pytest

from advrag.config import ModelPricing, Settings, load_settings
from advrag.core.errors import BudgetExceededError, PricingNotFoundError
from advrag.llm.budgeted import BudgetedLLM, build_budget_guard, wrap_with_budget
from advrag.llm.fake import FakeLLM
from advrag.llm.types import LLMRequest
from advrag.observability.tracing import Tracer

PRICING = {"fake-model": ModelPricing(input_per_mtok=1.0, output_per_mtok=5.0)}


def settings(tmp_path: Path, total: float = 1.0) -> Settings:
    cfg = tmp_path / "test.yaml"
    cfg.write_text("{}\n")
    return load_settings(
        cfg,
        paths={"state_dir": str(tmp_path)},
        budget={"total_limit_usd": total},
        pricing={k: v.model_dump() for k, v in PRICING.items()},
    )


async def test_successful_call_is_recorded(tmp_path: Path) -> None:
    s = settings(tmp_path)
    llm = wrap_with_budget(FakeLLM(["hello world"]), s)
    response = await llm.complete(LLMRequest.single("hi", tag="unit"))
    assert response.text == "hello world"
    records = llm.guard.ledger.records()
    assert len(records) == 1
    assert records[0].tag == "unit"
    assert records[0].cost_usd > 0
    assert llm.guard.remaining_usd() == pytest.approx(1.0 - records[0].cost_usd)


async def test_call_refused_before_reaching_provider(tmp_path: Path) -> None:
    s = settings(tmp_path, total=0.0001)
    inner = FakeLLM()
    llm = wrap_with_budget(inner, s)
    with pytest.raises(BudgetExceededError):
        await llm.complete(LLMRequest.single("hi", max_tokens=1000))
    assert inner.calls == []  # never sent: no money spent


async def test_failed_call_releases_reservation(tmp_path: Path) -> None:
    s = settings(tmp_path)
    llm = wrap_with_budget(FakeLLM(fail_with=RuntimeError("boom")), s)
    with pytest.raises(RuntimeError):
        await llm.complete(LLMRequest.single("hi"))
    assert llm.guard.remaining_usd() == pytest.approx(1.0)
    assert llm.guard.ledger.records() == []


async def test_concurrent_calls_cannot_overshoot(tmp_path: Path) -> None:
    # Each call reserves ~$0.005 worst case (1000 output tokens * $5/M); budget fits only a few.
    s = settings(tmp_path, total=0.012)
    llm = wrap_with_budget(FakeLLM(["x"], latency_s=0.01), s)  # calls overlap in flight
    results = await asyncio.gather(
        *(llm.complete(LLMRequest.single("hi", max_tokens=1000)) for _ in range(10)),
        return_exceptions=True,
    )
    refused = [r for r in results if isinstance(r, BudgetExceededError)]
    assert refused  # some calls were blocked
    assert llm.guard.total_spent_usd() <= 0.012


async def test_unpriced_model_is_rejected(tmp_path: Path) -> None:
    s = settings(tmp_path)
    with pytest.raises(PricingNotFoundError):
        BudgetedLLM(FakeLLM(model="unknown"), build_budget_guard(s), s.pricing)


async def test_cost_is_attached_to_current_span(tmp_path: Path) -> None:
    llm = wrap_with_budget(FakeLLM(["answer"]), settings(tmp_path))
    tracer = Tracer()
    with tracer.span("generate") as span:
        await llm.complete(LLMRequest.single("question"))
    assert span.attributes["llm_cost_usd"] > 0
    assert span.attributes["llm_model"] == "fake-model"
