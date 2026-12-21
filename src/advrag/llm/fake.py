"""Deterministic in-memory LLM for tests and offline development (costs nothing)."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Callable, Iterable
from pathlib import Path

from advrag.core.errors import NoRecordedResponseError
from advrag.core.models import stable_id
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


def replay(path: Path) -> Responder:
    """Responder that serves recorded responses, keyed by (request tag, last user message).

    Lets LLM-dependent stages be developed and evaluated offline: the responses in ``path`` were
    written ahead of time (JSONL lines of {"tag", "input", "output"}), and a request whose key was
    never recorded fails loudly instead of being answered with something made up.

    Long inputs (answer prompts, which contain all retrieved sources) are recorded as the
    ``stable_id`` hash of the message, so a recording is only served for the exact same sources.
    """
    recorded: dict[tuple[str, str], str] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                recorded[(row["tag"], row["input"])] = row["output"]

    def respond(request: LLMRequest) -> str:
        content = request.messages[-1].content
        for key in (content, stable_id(content)):
            if (request.tag, key) in recorded:
                return recorded[(request.tag, key)]
        raise NoRecordedResponseError(f"No recorded {request.tag!r} response for: {content[:80]!r}")

    return respond
