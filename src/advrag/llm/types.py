"""Provider-neutral request/response types for LLM calls.

Every provider adapter (Anthropic, OpenAI-compatible, fakes for tests) converts to and from these
types, so the rest of the system never imports a vendor SDK.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Role(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class Message(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: Role
    content: str


class LLMRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    messages: tuple[Message, ...]
    system: str | None = None
    max_tokens: int = Field(default=1024, gt=0)
    json_schema: dict[str, Any] | None = None
    """If set, the adapter requests structured output conforming to this JSON schema."""
    tag: str = "untagged"
    """Which pipeline component made the call (e.g. "query_router"); used for cost attribution."""

    @classmethod
    def single(cls, prompt: str, **kwargs: Any) -> LLMRequest:
        return cls(messages=(Message(role=Role.USER, content=prompt),), **kwargs)

    def prompt_chars(self) -> int:
        """Total characters of input text, used for pre-call cost estimation."""
        total = len(self.system or "") + sum(len(m.content) for m in self.messages)
        if self.json_schema is not None:
            total += len(str(self.json_schema))
        return total


class TokenUsage(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    """Includes any reasoning/thinking tokens, which providers bill as output."""
    cache_read_tokens: int = Field(default=0, ge=0)
    cache_write_tokens: int = Field(default=0, ge=0)


class LLMResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    text: str
    model: str
    usage: TokenUsage
    stop_reason: str | None = None
    latency_ms: float = 0.0
    batch: bool = False
    """True if served through a batch API (billed at a discount)."""
