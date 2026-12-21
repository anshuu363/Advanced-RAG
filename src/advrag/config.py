"""Typed application settings.

Precedence (highest first): environment variables > YAML config file > defaults in code.

* The YAML file (``configs/default.yaml`` or the path in ``ADVRAG_CONFIG``) holds experiment
  settings that belong in version control.
* Environment variables (``ADVRAG_<SECTION>__<FIELD>``, or a git-ignored ``.env``) override
  anything per machine or per run, e.g. ``ADVRAG_BUDGET__TOTAL_LIMIT_USD=5``.
* Secrets are never stored here. The Anthropic SDK resolves credentials itself
  (``ant auth login`` or ``ANTHROPIC_API_KEY``).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

from advrag.core.errors import ConfigError

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PathsSettings(_Section):
    data_dir: Path = Path("data")
    state_dir: Path = Path(".advrag")
    """Local, git-ignored runtime state (cost ledger, caches, traces)."""


class LLMSettings(_Section):
    provider: Literal["recorded", "anthropic"] = "recorded"
    """"recorded" replays responses written ahead of time and costs nothing."""
    recorded_file: Path = Path("data/eval/recorded_llm_responses.jsonl")
    model: str = "claude-haiku-5-5"
    max_tokens: int = Field(default=2048, gt=0)


class ModelPricing(_Section):
    """USD per million tokens. Optional long-context tier for models priced by prompt size."""

    input_per_mtok: float = Field(ge=0)
    output_per_mtok: float = Field(ge=0)
    cache_read_per_mtok: float | None = Field(default=None, ge=0)
    """If unknown, cache reads are charged at the full input price (conservative)."""
    cache_write_per_mtok: float | None = Field(default=None, ge=0)
    long_context_threshold: int | None = Field(default=None, gt=0)
    """Prompts with more input tokens than this are billed at the long-context prices."""
    long_input_per_mtok: float | None = Field(default=None, ge=0)
    long_output_per_mtok: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _check_long_tier(self) -> ModelPricing:
        tier = (self.long_context_threshold, self.long_input_per_mtok, self.long_output_per_mtok)
        if any(v is not None for v in tier) and not all(v is not None for v in tier):
            raise ValueError("long-context pricing needs threshold, input and output prices")
        return self


class BudgetSettings(_Section):
    total_limit_usd: float = Field(default=20.0, gt=0)
    """Hard cap on cumulative LLM spend for the whole project (persisted across runs)."""
    run_limit_usd: float | None = Field(default=None, gt=0)
    """Optional cap for a single process/run, e.g. one evaluation sweep."""
    warn_fraction: float = Field(default=0.8, gt=0, le=1)
    """Log a warning once cumulative spend passes this fraction of the total limit."""
    chars_per_token_estimate: float = Field(default=3.0, gt=0)
    """Used to over-estimate input tokens before a call (English averages ~4 chars/token)."""
    batch_discount: float = Field(default=0.5, gt=0, le=1)
    """Price multiplier for batch-API calls."""
    ledger_file: str = "cost_ledger.jsonl"


class RetrievalSettings(_Section):
    chunks_file: Path = Path("data/processed/chunks_structure.jsonl")
    mode: Literal["dense", "sparse", "hybrid"] = "hybrid"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    reranker_model: str | None = "Xenova/ms-marco-MiniLM-L-6-v2"
    """Cross-encoder used to re-order the candidates; null disables reranking."""
    reranker_file: str = "onnx/model_quantized.onnx"
    """Which ONNX export to run: int8-quantised, or "onnx/model.onnx" for full precision (twice as
    slow for almost the same quality, see Phase 7)."""
    candidates: int = Field(default=30, gt=0)
    """How many results each first-stage retriever returns for fusion."""
    rerank_depth: int = Field(default=30, gt=0)
    """How many fused candidates the cross-encoder scores; this sets most of the search time."""
    rrf_k: int = Field(default=60, gt=0)
    qdrant_url: str | None = None
    """Qdrant server URL; when null, Qdrant runs embedded and persists to qdrant_path."""
    qdrant_path: Path = Path("data/indexes/qdrant")
    collection: str = "chunks_structure"


class LoggingSettings(_Section):
    level: str = "INFO"
    json_format: bool = False


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ADVRAG_",
        env_nested_delimiter="__",
        env_file=".env",
        extra="forbid",
    )

    paths: PathsSettings = PathsSettings()
    llm: LLMSettings = LLMSettings()
    budget: BudgetSettings = BudgetSettings()
    pricing: dict[str, ModelPricing] = Field(default_factory=dict)
    retrieval: RetrievalSettings = RetrievalSettings()
    logging: LoggingSettings = LoggingSettings()

    @property
    def ledger_path(self) -> Path:
        return self.paths.state_dir / self.budget.ledger_file

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Values loaded from YAML arrive as init kwargs; putting env sources first makes
        # environment variables override the YAML file.
        return env_settings, dotenv_settings, init_settings, file_secret_settings


def load_settings(config_path: str | Path | None = None, **overrides: Any) -> Settings:
    """Load settings from YAML (if present), then apply env vars and explicit ``overrides``.

    ``overrides`` are top-level sections, e.g. ``load_settings(budget={"total_limit_usd": 1})``.
    They are merged into the YAML values and are still overridden by environment variables.
    """
    path = Path(config_path or os.environ.get("ADVRAG_CONFIG") or DEFAULT_CONFIG_PATH)
    data: dict[str, Any] = {}
    if path.exists():
        try:
            loaded = yaml.safe_load(path.read_text()) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ConfigError(f"{path} must contain a mapping at the top level")
        data = loaded
    elif config_path is not None:
        raise ConfigError(f"Config file not found: {path}")

    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(data.get(key), dict):
            data[key] = {**data[key], **value}
        else:
            data[key] = value
    return Settings(**data)
