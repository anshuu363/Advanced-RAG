"""Query understanding: decide what a question needs and which searches to run for it.

One LLM call (``QueryAnalyzer``) returns the question's intent and the search queries to run:
* a simple question  -> one rewritten, search-friendly query;
* a comparison or multi-hop question -> one sub-query per entity or step, so each piece of
  evidence gets its own search instead of competing inside one query vector;
* an out-of-scope question -> no queries (nothing to retrieve; Phase 6 declines to answer).

A second, optional call (``HydeGenerator``, Hypothetical Document Embeddings) writes a short
passage that *would* answer the question. Searching with that passage matches the wording of
real passages better than the question does. It may be factually wrong; it is only a search key
and never shown to the user.

If the LLM returns something unusable, the analyzer falls back to searching with the original
question, so a bad response can cost quality but never break retrieval.
"""

from __future__ import annotations

import json
import logging

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from advrag.core.interfaces import LLMClient
from advrag.core.models import QueryIntent
from advrag.llm.types import LLMRequest

logger = logging.getLogger(__name__)


class QueryAnalysis(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    intent: QueryIntent
    queries: list[str] = Field(default_factory=list, max_length=4)
    """Search queries to run; empty means nothing should be retrieved (out of scope)."""


ANALYZE_SYSTEM = """\
You plan searches over a corpus of research papers on retrieval-augmented generation,
information retrieval and language models.

Classify the user's question and return the search queries needed to answer it:
- factoid: one fact from one place -> return 1 query, rewritten to be specific and
  self-contained (keep names, models, datasets and numbers; drop filler words).
- comparison: compares or contrasts two or more things -> return one query per thing.
- multi_hop: needs one fact to find another -> return one query per step, in order.
- summary: asks for an overview of a topic -> return 1 to 3 queries covering its aspects.
- out_of_scope: unrelated to the corpus -> return no queries.
Return at most 4 queries."""

ANALYZE_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": [i.value for i in QueryIntent]},
        "queries": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
    },
    "required": ["intent", "queries"],
    "additionalProperties": False,
}

HYDE_SYSTEM = """\
Write a short passage (2 to 3 sentences) from a research paper that answers the question.
Write it in the style of a paper, stating the answer directly. Return only the passage."""


class QueryAnalyzer:
    def __init__(self, llm: LLMClient, max_tokens: int = 300) -> None:
        self.llm = llm
        self.max_tokens = max_tokens

    async def analyze(self, question: str) -> QueryAnalysis:
        request = LLMRequest.single(
            question,
            system=ANALYZE_SYSTEM,
            json_schema=ANALYZE_SCHEMA,
            max_tokens=self.max_tokens,
            tag="query_analysis",
        )
        response = await self.llm.complete(request)
        try:
            analysis = QueryAnalysis.model_validate(json.loads(response.text))
        except (json.JSONDecodeError, ValidationError) as exc:
            logger.warning("Unusable query analysis, searching with the question: %s", exc)
            return QueryAnalysis(intent=QueryIntent.FACTOID, queries=[question])
        if analysis.intent is not QueryIntent.OUT_OF_SCOPE and not analysis.queries:
            return analysis.model_copy(update={"queries": [question]})
        return analysis


class HydeGenerator:
    def __init__(self, llm: LLMClient, max_tokens: int = 200) -> None:
        self.llm = llm
        self.max_tokens = max_tokens

    async def passage(self, question: str) -> str:
        request = LLMRequest.single(
            question, system=HYDE_SYSTEM, max_tokens=self.max_tokens, tag="hyde"
        )
        return (await self.llm.complete(request)).text.strip()
