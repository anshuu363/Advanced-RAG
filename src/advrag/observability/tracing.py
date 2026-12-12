"""Minimal span-based tracing for pipeline runs.

Each query gets a :class:`Tracer`; every pipeline step opens a span. Spans nest automatically
through a :class:`contextvars.ContextVar`, which also works across ``asyncio`` tasks (each task
inherits the context it was created in). The resulting tree records timing, inputs/outputs and
decisions ("evidence insufficient → reformulating query"), and feeds the UI trace view and
evaluation reports.

Why not OpenTelemetry? It needs an exporter and a backend to be useful, while the main consumer
here is our own UI and eval tooling. The span model is deliberately OTel-shaped (trace id, span
id, parent id, attributes, status) so an OTel exporter can be added later without changing call
sites.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

_current_span: ContextVar[Span | None] = ContextVar("advrag_current_span", default=None)


@dataclass
class Span:
    name: str
    trace_id: str
    span_id: str
    parent_id: str | None
    start_time: float
    end_time: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    status: str = "ok"
    error: str | None = None

    @property
    def duration_ms(self) -> float | None:
        if self.end_time is None:
            return None
        return (self.end_time - self.start_time) * 1000

    def set(self, **attributes: Any) -> None:
        self.attributes.update(attributes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "duration_ms": self.duration_ms,
            "attributes": self.attributes,
            "status": self.status,
            "error": self.error,
        }


class Tracer:
    """Collects the spans of one trace (typically one user query)."""

    def __init__(self, trace_id: str | None = None) -> None:
        self.trace_id = trace_id or uuid.uuid4().hex
        self.spans: list[Span] = []

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[Span]:
        parent = _current_span.get()
        span = Span(
            name=name,
            trace_id=self.trace_id,
            span_id=uuid.uuid4().hex[:16],
            parent_id=parent.span_id if parent else None,
            start_time=time.perf_counter(),
            attributes=dict(attributes),
        )
        token = _current_span.set(span)
        try:
            yield span
        except BaseException as exc:
            span.status = "error"
            span.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            span.end_time = time.perf_counter()
            _current_span.reset(token)
            self.spans.append(span)

    def export(self) -> list[dict[str, Any]]:
        """Spans in start order."""
        return [s.to_dict() for s in sorted(self.spans, key=lambda s: s.start_time)]


def current_span() -> Span | None:
    """The innermost open span in the current context, if any."""
    return _current_span.get()
