from pathlib import Path

import pytest

from advrag.config import ModelPricing
from advrag.core.errors import BudgetExceededError
from advrag.llm.types import LLMRequest, TokenUsage
from advrag.observability.cost import (
    BudgetGuard,
    CostLedger,
    CostRecord,
    LedgerCorruptError,
    compute_cost,
    estimate_max_cost,
)

HAIKU = ModelPricing(
    input_per_mtok=0.10,
    output_per_mtok=0.50,
    long_context_threshold=100_000,
    long_input_per_mtok=0.50,
    long_output_per_mtok=2.50,
)


def record(cost: float, tag: str = "t") -> CostRecord:
    return CostRecord(
        run_id="r", tag=tag, model="m", input_tokens=1, output_tokens=1, cost_usd=cost
    )


# ---------------------------------------------------------------- pricing


def test_compute_cost_standard_tier() -> None:
    usage = TokenUsage(input_tokens=50_000, output_tokens=10_000)
    assert compute_cost(HAIKU, usage) == pytest.approx((50_000 * 0.10 + 10_000 * 0.50) / 1e6)


def test_compute_cost_long_context_tier() -> None:
    usage = TokenUsage(input_tokens=200_000, output_tokens=1_000)
    expected = (200_000 * 0.50 + 1_000 * 2.50) / 1_000_000
    assert compute_cost(HAIKU, usage) == pytest.approx(expected)


def test_compute_cost_batch_discount() -> None:
    usage = TokenUsage(input_tokens=50_000)
    full = compute_cost(HAIKU, usage)
    assert compute_cost(HAIKU, usage, batch=True, batch_discount=0.5) == pytest.approx(full / 2)


def test_cache_reads_default_to_input_price_when_unknown() -> None:
    usage = TokenUsage(cache_read_tokens=50_000)
    assert compute_cost(HAIKU, usage) == pytest.approx(50_000 * 0.10 / 1e6)


def test_estimate_is_an_upper_bound_on_typical_text() -> None:
    prompt = "The quick brown fox jumps over the lazy dog. " * 200  # ~4.4 chars/token English
    request = LLMRequest.single(prompt, max_tokens=500)
    realistic = compute_cost(HAIKU, TokenUsage(input_tokens=len(prompt) // 4, output_tokens=500))
    assert estimate_max_cost(HAIKU, request, chars_per_token=3.0) > realistic


# ---------------------------------------------------------------- ledger


def test_ledger_persists_across_instances(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    CostLedger(path).append(record(0.25))
    CostLedger(path).append(record(0.50))
    assert CostLedger(path).total_usd() == pytest.approx(0.75)


def test_ledger_reads_incrementally(tmp_path: Path) -> None:
    ledger = CostLedger(tmp_path / "l.jsonl")
    ledger.append(record(0.1))
    assert ledger.total_usd() == pytest.approx(0.1)
    other_process = CostLedger(tmp_path / "l.jsonl")
    other_process.append(record(0.2))
    assert ledger.total_usd() == pytest.approx(0.3)


def test_ledger_ignores_partial_trailing_line(tmp_path: Path) -> None:
    path = tmp_path / "l.jsonl"
    ledger = CostLedger(path)
    ledger.append(record(0.1))
    with path.open("a") as f:
        f.write('{"run_id": "r", "tag"')  # writer mid-flush
    assert ledger.total_usd() == pytest.approx(0.1)


def test_corrupt_ledger_fails_closed(tmp_path: Path) -> None:
    path = tmp_path / "l.jsonl"
    path.write_text("not json\n")
    with pytest.raises(LedgerCorruptError):
        CostLedger(path).total_usd()


# ---------------------------------------------------------------- guard


def make_guard(tmp_path: Path, total: float = 1.0, run: float | None = None) -> BudgetGuard:
    return BudgetGuard(CostLedger(tmp_path / "l.jsonl"), total_limit_usd=total, run_limit_usd=run)


def test_guard_refuses_when_total_would_be_exceeded(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, total=1.0)
    guard.ledger.append(record(0.9))
    with pytest.raises(BudgetExceededError):
        guard.reserve(0.2)
    guard.reserve(0.05)  # still fits


def test_reservations_count_against_budget(tmp_path: Path) -> None:
    """Concurrent calls must not all pass the check before any is recorded."""
    guard = make_guard(tmp_path, total=1.0)
    guard.reserve(0.6)
    with pytest.raises(BudgetExceededError):
        guard.reserve(0.6)


def test_commit_records_actual_cost_and_frees_reservation(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, total=1.0)
    res = guard.reserve(0.8)
    guard.commit(res, record(0.1))
    assert guard.total_spent_usd() == pytest.approx(0.1)
    assert guard.remaining_usd() == pytest.approx(0.9)
    assert guard.run_spent_usd == pytest.approx(0.1)


def test_release_frees_reservation_without_charging(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, total=1.0)
    guard.release(guard.reserve(0.8))
    assert guard.remaining_usd() == pytest.approx(1.0)


def test_run_limit_is_separate_from_total(tmp_path: Path) -> None:
    guard = make_guard(tmp_path, total=10.0, run=0.5)
    guard.ledger.append(record(5.0))  # earlier runs don't count towards this run's limit
    guard.commit(guard.reserve(0.3), record(0.3))
    with pytest.raises(BudgetExceededError, match="run budget"):
        guard.reserve(0.3)


def test_warning_logged_once_past_threshold(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    guard = make_guard(tmp_path, total=1.0)
    guard.commit(guard.reserve(0.85), record(0.85))
    guard.commit(guard.reserve(0.01), record(0.01))
    warnings = [r for r in caplog.records if "passed" in r.getMessage()]
    assert len(warnings) == 1
