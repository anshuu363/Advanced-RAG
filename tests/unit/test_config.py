from pathlib import Path

import pytest
from pydantic import ValidationError

from advrag.config import ModelPricing, load_settings
from advrag.core.errors import ConfigError

REPO_CONFIG = Path(__file__).parents[2] / "configs" / "default.yaml"


def test_repo_default_config_loads() -> None:
    settings = load_settings(REPO_CONFIG)
    assert settings.budget.total_limit_usd == 20.0
    assert settings.llm.model in settings.pricing


def test_yaml_values_are_applied(tmp_path: Path) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("llm:\n  model: m1\nbudget:\n  total_limit_usd: 3\n")
    settings = load_settings(cfg)
    assert settings.llm.model == "m1"
    assert settings.budget.total_limit_usd == 3
    assert settings.budget.warn_fraction == 0.8  # untouched default


def test_env_overrides_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("budget:\n  total_limit_usd: 3\n  warn_fraction: 0.5\n")
    monkeypatch.setenv("ADVRAG_BUDGET__TOTAL_LIMIT_USD", "7.5")
    settings = load_settings(cfg)
    assert settings.budget.total_limit_usd == 7.5
    assert settings.budget.warn_fraction == 0.5  # YAML value kept for fields not in env


def test_explicit_overrides_merge_into_sections(tmp_path: Path) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("budget:\n  warn_fraction: 0.5\n")
    settings = load_settings(cfg, budget={"total_limit_usd": 1.0})
    assert settings.budget.total_limit_usd == 1.0
    assert settings.budget.warn_fraction == 0.5


def test_unknown_keys_are_rejected(tmp_path: Path) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("budget:\n  totl_limit_usd: 3\n")
    with pytest.raises(ValidationError):
        load_settings(cfg)


def test_missing_explicit_config_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_settings(tmp_path / "nope.yaml")


def test_invalid_yaml_raises(tmp_path: Path) -> None:
    cfg = tmp_path / "c.yaml"
    cfg.write_text("budget: [unclosed\n")
    with pytest.raises(ConfigError):
        load_settings(cfg)


def test_long_context_pricing_requires_all_fields() -> None:
    with pytest.raises(ValidationError):
        ModelPricing(input_per_mtok=1, output_per_mtok=1, long_context_threshold=100)
