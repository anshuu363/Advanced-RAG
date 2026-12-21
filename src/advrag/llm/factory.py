"""Build the LLM client named in the config."""

from __future__ import annotations

from advrag.config import Settings
from advrag.core.errors import ConfigError
from advrag.core.interfaces import LLMClient
from advrag.llm.fake import FakeLLM, replay


def build_llm(settings: Settings) -> LLMClient:
    if settings.llm.provider == "recorded":
        return FakeLLM(replay(settings.llm.recorded_file), model="recorded")
    # Placeholder (Phase 8): create the Anthropic client here and return it as
    #   CachedLLM(wrap_with_budget(client, settings), settings.paths.state_dir / "llm_cache.jsonl")
    # so every call is budget-checked, recorded in the ledger, and never paid for twice.
    raise ConfigError("The Anthropic client is not connected yet; set llm.provider to 'recorded'.")
