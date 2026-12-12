"""Cost accounting and budget enforcement for LLM calls.

The project has a hard spending limit, so cost control is enforced in code rather than left to
discipline:

1. **Pricing** - :func:`compute_cost` turns token usage into USD from the configured price table,
   including long-context tiers, prompt-cache pricing and batch discounts.
2. **Ledger** - :class:`CostLedger` is an append-only JSONL file recording every billed call. It
   persists across processes and sessions, so the limit is on *cumulative project spend*, not
   per run. It is read incrementally (only new bytes) so checking the total stays cheap.
3. **Guard** - :class:`BudgetGuard` uses a *reserve → commit/release* protocol. Before a call it
   reserves the worst-case cost (estimated input tokens + ``max_tokens`` of output) and refuses
   the call if spend + outstanding reservations + this reservation would exceed a limit. This
   stays correct when many calls run concurrently, which a simple "check total, then call"
   would not: N parallel calls could each pass the check before any of them is recorded.

The ledger fails closed: if it is unreadable or corrupt, calls are refused rather than allowed
with an unknown spend.
"""

from __future__ import annotations

import fcntl
import logging
import math
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from advrag.config import ModelPricing
from advrag.core.errors import BudgetExceededError
from advrag.core.models import utc_now
from advrag.llm.types import LLMRequest, TokenUsage

logger = logging.getLogger(__name__)

_PER_MESSAGE_OVERHEAD_TOKENS = 10
_DEFAULT_CACHE_WRITE_MULTIPLIER = 1.25


def compute_cost(
    pricing: ModelPricing,
    usage: TokenUsage,
    *,
    batch: bool = False,
    batch_discount: float = 0.5,
) -> float:
    """Return the USD cost of one call."""
    prompt_tokens = usage.input_tokens + usage.cache_read_tokens + usage.cache_write_tokens
    input_price, output_price = pricing.input_per_mtok, pricing.output_per_mtok
    if (
        pricing.long_context_threshold is not None
        and prompt_tokens > pricing.long_context_threshold
    ):
        assert pricing.long_input_per_mtok is not None  # guaranteed by ModelPricing validator
        assert pricing.long_output_per_mtok is not None
        input_price, output_price = pricing.long_input_per_mtok, pricing.long_output_per_mtok

    cache_read_price = (
        pricing.cache_read_per_mtok if pricing.cache_read_per_mtok is not None else input_price
    )
    cache_write_price = (
        pricing.cache_write_per_mtok
        if pricing.cache_write_per_mtok is not None
        else input_price * _DEFAULT_CACHE_WRITE_MULTIPLIER
    )
    cost = (
        usage.input_tokens * input_price
        + usage.output_tokens * output_price
        + usage.cache_read_tokens * cache_read_price
        + usage.cache_write_tokens * cache_write_price
    ) / 1_000_000
    return cost * batch_discount if batch else cost


def estimate_max_cost(
    pricing: ModelPricing, request: LLMRequest, *, chars_per_token: float
) -> float:
    """Upper-bound estimate of a call's cost, used for budget reservations.

    Input tokens are over-estimated from character count (``chars_per_token`` is set below the
    ~4 chars/token typical of English); output is assumed to use all of ``max_tokens``.
    """
    input_tokens = math.ceil(request.prompt_chars() / chars_per_token) + (
        _PER_MESSAGE_OVERHEAD_TOKENS * (len(request.messages) + 1)
    )
    worst_case = TokenUsage(input_tokens=input_tokens, output_tokens=request.max_tokens)
    return compute_cost(pricing, worst_case)


class CostRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    timestamp: datetime = Field(default_factory=utc_now)
    run_id: str
    tag: str
    model: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    batch: bool = False
    cost_usd: float = Field(ge=0)


class LedgerCorruptError(BudgetExceededError):
    """The ledger can't be read, so spend is unknown and calls are refused (fail closed)."""


class CostLedger:
    """Append-only JSONL ledger of billed LLM calls, safe across threads and processes."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)
        self._lock = threading.Lock()
        self._offset = 0
        self._line_no = 0
        self._total = 0.0

    def append(self, record: CostRecord) -> None:
        line = record.model_dump_json() + "\n"
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                f.write(line)
                f.flush()
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def total_usd(self) -> float:
        """Cumulative spend, reading only lines appended since the last call."""
        with self._lock:
            self._read_new_records()
            return self._total

    def records(self) -> list[CostRecord]:
        with self._lock, self.path.open("r", encoding="utf-8") as f:
            return [self._parse(line, i) for i, line in enumerate(f, start=1) if line.strip()]

    def _read_new_records(self) -> None:
        with self.path.open("rb") as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            try:
                f.seek(self._offset)
                data = f.read()
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
        # Only consume complete lines; a partially written last line is picked up next time.
        end = data.rfind(b"\n")
        if end == -1:
            return
        complete = data[: end + 1]
        for line in complete.decode("utf-8").splitlines():
            self._line_no += 1
            if line.strip():
                self._total += self._parse(line, self._line_no).cost_usd
        self._offset += len(complete)

    def _parse(self, line: str, line_no: int) -> CostRecord:
        try:
            return CostRecord.model_validate_json(line)
        except ValidationError as exc:
            raise LedgerCorruptError(
                f"Cost ledger {self.path} is corrupt at line {line_no}; refusing LLM calls "
                f"until it is fixed. ({exc.errors()[0]['msg']})"
            ) from exc


@dataclass(frozen=True)
class Reservation:
    id: str
    amount_usd: float


class BudgetGuard:
    """Refuses LLM calls that could push spend past the total or per-run limit."""

    def __init__(
        self,
        ledger: CostLedger,
        total_limit_usd: float,
        run_limit_usd: float | None = None,
        warn_fraction: float = 0.8,
    ) -> None:
        self.ledger = ledger
        self.total_limit_usd = total_limit_usd
        self.run_limit_usd = run_limit_usd
        self.warn_fraction = warn_fraction
        self._lock = threading.Lock()
        self._reservations: dict[str, float] = {}
        self._run_spent = 0.0
        self._warned = False

    @property
    def run_spent_usd(self) -> float:
        return self._run_spent

    def total_spent_usd(self) -> float:
        return self.ledger.total_usd()

    def remaining_usd(self) -> float:
        with self._lock:
            reserved = sum(self._reservations.values())
        return max(0.0, self.total_limit_usd - self.total_spent_usd() - reserved)

    def reserve(self, amount_usd: float) -> Reservation:
        with self._lock:
            reserved = sum(self._reservations.values())
            spent = self.ledger.total_usd()
            if spent + reserved + amount_usd > self.total_limit_usd:
                raise BudgetExceededError(
                    f"Refusing LLM call: worst-case cost ${amount_usd:.4f} would exceed the total "
                    f"budget (spent ${spent:.4f}, reserved ${reserved:.4f}, "
                    f"limit ${self.total_limit_usd:.2f})."
                )
            if (
                self.run_limit_usd is not None
                and self._run_spent + reserved + amount_usd > self.run_limit_usd
            ):
                raise BudgetExceededError(
                    f"Refusing LLM call: worst-case cost ${amount_usd:.4f} would exceed the run "
                    f"budget (run spent ${self._run_spent:.4f}, limit ${self.run_limit_usd:.2f})."
                )
            reservation = Reservation(id=uuid.uuid4().hex, amount_usd=amount_usd)
            self._reservations[reservation.id] = amount_usd
            return reservation

    def commit(self, reservation: Reservation, record: CostRecord) -> None:
        """Record the actual cost of a completed call and free its reservation."""
        self.ledger.append(record)
        with self._lock:
            self._reservations.pop(reservation.id, None)
            self._run_spent += record.cost_usd
        if record.cost_usd > reservation.amount_usd:
            logger.warning(
                "Call cost $%.6f exceeded its reservation $%.6f (tag=%s)",
                record.cost_usd,
                reservation.amount_usd,
                record.tag,
            )
        self._maybe_warn()

    def release(self, reservation: Reservation) -> None:
        """Free a reservation for a call that failed before being billed."""
        with self._lock:
            self._reservations.pop(reservation.id, None)

    def _maybe_warn(self) -> None:
        spent = self.ledger.total_usd()
        if not self._warned and spent >= self.warn_fraction * self.total_limit_usd:
            self._warned = True
            logger.warning(
                "LLM spend $%.2f has passed %.0f%% of the $%.2f budget",
                spent,
                self.warn_fraction * 100,
                self.total_limit_usd,
            )
