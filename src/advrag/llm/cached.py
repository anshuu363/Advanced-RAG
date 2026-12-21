"""Disk cache of LLM responses: repeating an identical request is instant and free.

Wrap it *around* the budgeted client, so a cached answer never reaches the ledger. It mainly
protects the project budget: an evaluation that is re-run, or stopped halfway, pays only for the
requests it has not made before.
"""

from __future__ import annotations

import json
from pathlib import Path

from advrag.core.interfaces import LLMClient
from advrag.core.models import stable_id
from advrag.llm.types import LLMRequest, LLMResponse


class CachedLLM:
    """The key covers the model and the whole request (system prompt, messages, schema, limits),
    so editing a prompt never serves an old answer. Truncated or refused responses are not kept.
    """

    def __init__(self, inner: LLMClient, path: Path) -> None:
        self.inner = inner
        self.path = path
        self._responses: dict[str, LLMResponse] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self._responses[row["key"]] = LLMResponse.model_validate(row["response"])

    @property
    def model(self) -> str:
        return self.inner.model

    async def complete(self, request: LLMRequest) -> LLMResponse:
        key = stable_id(self.model, request.model_dump_json())
        if key in self._responses:
            return self._responses[key]
        response = await self.inner.complete(request)
        if response.stop_reason == "end_turn":
            self._responses[key] = response
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                row = {"key": key, "response": response.model_dump(mode="json")}
                f.write(json.dumps(row) + "\n")
        return response
