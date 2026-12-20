"""Download a HotpotQA subset and turn it into a retrieval corpus plus labelled questions.

Uses the first N questions of the dev split (distractor setting) from the Hugging Face dataset
server, which returns JSON, so no extra dependency is needed. Every question brings 10 Wikipedia
paragraphs (2 supporting + 8 distractors chosen to look similar); all of them are pooled into
one corpus that every question is searched against.

Usage:
    uv run python scripts/prepare_hotpotqa.py              # 200 questions
    ADVRAG_RETRIEVAL__CHUNKS_FILE=data/processed/chunks_hotpotqa.jsonl \
        ADVRAG_RETRIEVAL__COLLECTION=hotpotqa uv run python scripts/build_index.py
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from typing import Any

from advrag.evaluation.datasets import hotpotqa_to_eval
from advrag.ingestion.pipeline import save_jsonl

ROOT = Path(__file__).resolve().parents[1]
API = (
    "https://datasets-server.huggingface.co/rows?dataset=hotpotqa/hotpot_qa"
    "&config=distractor&split=validation&offset={offset}&length={length}"
)
PAGE = 100  # the server's maximum page size


def fetch_rows(n: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    while len(rows) < n:
        url = API.format(offset=len(rows), length=min(PAGE, n - len(rows)))
        request = urllib.request.Request(url, headers={"User-Agent": "advrag-corpus-script"})
        with urllib.request.urlopen(request, timeout=60) as response:
            rows += [r["row"] for r in json.load(response)["rows"]]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-n", type=int, default=200, help="number of questions")
    args = parser.parse_args()

    chunks, questions = hotpotqa_to_eval(fetch_rows(args.n))
    save_jsonl(chunks, ROOT / "data/processed/chunks_hotpotqa.jsonl")
    save_jsonl(questions, ROOT / f"data/eval/hotpotqa_dev{args.n}.jsonl")
    types = {t: sum(q.type == t for q in questions) for t in {q.type for q in questions}}
    print(f"{len(questions)} questions {types}; corpus of {len(chunks)} paragraphs")


if __name__ == "__main__":
    main()
