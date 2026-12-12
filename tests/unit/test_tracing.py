import asyncio

import pytest

from advrag.observability.tracing import Tracer, current_span


def test_spans_nest_and_record_timing() -> None:
    tracer = Tracer()
    with tracer.span("query", text="q") as outer:
        with tracer.span("retrieve") as inner:
            inner.set(hits=5)
        assert current_span() is outer
    assert current_span() is None

    exported = tracer.export()
    assert [s["name"] for s in exported] == ["query", "retrieve"]
    assert exported[1]["parent_id"] == exported[0]["span_id"]
    assert exported[1]["attributes"] == {"hits": 5}
    assert all(s["duration_ms"] is not None for s in exported)


def test_error_marks_span() -> None:
    tracer = Tracer()
    with pytest.raises(ValueError, match="bad"), tracer.span("step"):
        raise ValueError("bad")
    assert tracer.spans[0].status == "error"
    assert "bad" in (tracer.spans[0].error or "")


async def test_parallel_tasks_get_correct_parents() -> None:
    tracer = Tracer()

    async def sub(name: str) -> None:
        with tracer.span(name):
            await asyncio.sleep(0.01)

    with tracer.span("root") as root:
        await asyncio.gather(sub("a"), sub("b"))

    children = [s for s in tracer.spans if s.name in {"a", "b"}]
    assert {s.parent_id for s in children} == {root.span_id}
