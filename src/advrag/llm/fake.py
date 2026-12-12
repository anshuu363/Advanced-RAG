"""Deterministic in-memory LLM for tests and offline development (costs nothing)."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable, Iterable

from advrag.core.registry import LLM_CLIENTS
from advrag.llm.types import LLMRequest, LLMResponse, TokenUsage

Responder = Callable[[LLMRequest], str]


@LLM_CLIENTS.register("fake")
class FakeLLM:
    """Returns scripted responses and reports approximate token usage (~4 chars per token).

    ``responses`` may be a list (returned in order, cycling) or a function of the request.
    """

    def __init__(
        self,
        responses: Iterable[str] | Responder | None = None,
        *,
        model: str = "fake-model",
        fail_with: Exception | None = None,
        latency_s: float = 0.0,
    ) -> None:
        self._model = model
        self._fail_with = fail_with
        self._latency_s = latency_s
        self.calls: list[LLMRequest] = []
        if callable(responses):
            self._responder: Responder = responses
        else:
            scripted = list(responses) if responses is not None else ["ok"]
            if not scripted:
                raise ValueError("responses must not be empty")
            self._responder = lambda _req: scripted[(len(self.calls) - 1) % len(scripted)]

    @property
    def model(self) -> str:
        return self._model

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        if self._latency_s:
            await asyncio.sleep(self._latency_s)
        if self._fail_with is not None:
            raise self._fail_with
        text = self._responder(request)
        return LLMResponse(
            text=text,
            model=self._model,
            usage=TokenUsage(
                input_tokens=math.ceil(request.prompt_chars() / 4),
                output_tokens=min(request.max_tokens, math.ceil(len(text) / 4)),
            ),
            stop_reason="end_turn",
        )
