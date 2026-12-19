"""Download the arXiv paper corpus (RAG and retrieval research) into data/raw/arxiv/.

These PDFs are the demo corpus and test structure-aware ingestion (sections, tables, pages).
Files are skipped if already present. arXiv asks automated clients to wait between requests.

Usage:  uv run python scripts/download_arxiv.py
"""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "arxiv"

PAPERS = {
    "2005.11401": "RAG for knowledge-intensive NLP (Lewis et al.)",
    "2004.04906": "Dense Passage Retrieval (DPR)",
    "2002.08909": "REALM",
    "2007.01282": "Fusion-in-Decoder",
    "2112.04426": "RETRO",
    "2208.03299": "Atlas",
    "2004.12832": "ColBERT",
    "1908.10084": "Sentence-BERT",
    "2104.08663": "BEIR benchmark",
    "2212.03533": "E5 text embeddings",
    "2309.07597": "C-Pack / BGE embeddings",
    "2212.10496": "HyDE",
    "2305.14283": "Query rewriting for RAG",
    "2210.03350": "Self-Ask",
    "2212.10509": "IRCoT",
    "2305.06983": "FLARE (active retrieval)",
    "2310.11511": "Self-RAG",
    "2401.15884": "Corrective RAG (CRAG)",
    "2403.14403": "Adaptive-RAG",
    "2309.11495": "Chain-of-Verification",
    "2305.14251": "FActScore",
    "2309.15217": "RAGAS",
    "2307.03172": "Lost in the Middle",
    "2401.18059": "RAPTOR",
    "2404.16130": "GraphRAG",
    "2312.10997": "RAG survey (Gao et al.)",
    "1809.09600": "HotpotQA",
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for arxiv_id, name in PAPERS.items():
        target = OUT_DIR / f"{arxiv_id}.pdf"
        if target.exists():
            continue
        request = urllib.request.Request(
            f"https://arxiv.org/pdf/{arxiv_id}", headers={"User-Agent": "advrag-corpus-script"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        if not data.startswith(b"%PDF"):
            print(f"  ! {arxiv_id}: response is not a PDF, skipped")
            continue
        target.write_bytes(data)
        print(f"  {arxiv_id}  {len(data) / 1e6:5.1f} MB  {name}")
        time.sleep(3)
    print(f"{len(list(OUT_DIR.glob('*.pdf')))} PDFs in {OUT_DIR}")


if __name__ == "__main__":
    main()
