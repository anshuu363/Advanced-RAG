"""Budget-enforcing wrapper around any :class:`~advrag.core.interfaces.LLMClient`.

All LLM access in the pipeline goes through :class:`BudgetedLLM` (see :func:`build_llm`), so no
component can spend money without it being estimated, checked against the limits, and recorded.
"""

from __future__ import annotations

import uuid

from advrag.config import ModelPricing, Settings
from advrag.core.errors import PricingNotFoundError
from advrag.core.interfaces import LLMClient
from advrag.llm.types import LLMRequest, LLMResponse
from advrag.observability.cost import (
    BudgetGuard,
    CostLedger,
    CostRecord,
    compute_cost,
    estimate_max_cost,
)
from advrag.observability.tracing import current_span


class BudgetedLLM:
    def __init__(
        self,
        inner: LLMClient,
        guard: BudgetGuard,
        pricing: dict[str, ModelPricing],
        *,
        chars_per_token: float = 3.0,
        batch_discount: float = 0.5,
        run_id: str | None = None,
    ) -> None:
        if inner.model not in pricing:
            raise PricingNotFoundError(
                f"No pricing configured for model '{inner.model}'; add it under `pricing:` "
                "in the config so its spend can be tracked."
            )
        self.inner = inner
        self.guard = guard
        self.pricing = pricing[inner.model]
        self.chars_per_token = chars_per_token
        self.batch_discount = batch_discount
        self.run_id = run_id or uuid.uuid4().hex[:12]

    @property
    def model(self) -> str:
        return self.inner.model

    async def complete(self, request: LLMRequest) -> LLMResponse:
        estimate = estimate_max_cost(self.pricing, request, chars_per_token=self.chars_per_token)
        reservation = self.guard.reserve(estimate)
        try:
            response = await self.inner.complete(request)
        except BaseException:
            self.guard.release(reservation)
            raise

        usage = response.usage
        cost = compute_cost(
            self.pricing, usage, batch=response.batch, batch_discount=self.batch_discount
        )
        self.guard.commit(
            reservation,
            CostRecord(
                run_id=self.run_id,
                tag=request.tag,
                model=response.model,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_tokens=usage.cache_read_tokens,
                cache_write_tokens=usage.cache_write_tokens,
                batch=response.batch,
                cost_usd=cost,
            ),
        )
        span = current_span()
        if span is not None:
            span.set(
                llm_model=response.model,
                llm_input_tokens=usage.input_tokens,
                llm_output_tokens=usage.output_tokens,
                llm_cost_usd=round(cost, 6),
            )
        return response


def build_budget_guard(settings: Settings) -> BudgetGuard:
    return BudgetGuard(
        ledger=CostLedger(settings.ledger_path),
        total_limit_usd=settings.budget.total_limit_usd,
        run_limit_usd=settings.budget.run_limit_usd,
        warn_fraction=settings.budget.warn_fraction,
    )


def wrap_with_budget(
    inner: LLMClient, settings: Settings, guard: BudgetGuard | None = None
) -> BudgetedLLM:
    """Wrap a raw client so every call is budget-checked and recorded in the ledger."""
    return BudgetedLLM(
        inner,
        guard or build_budget_guard(settings),
        settings.pricing,
        chars_per_token=settings.budget.chars_per_token_estimate,
        batch_discount=settings.budget.batch_discount,
    )
