from __future__ import annotations

from pathlib import Path

from standardrag.db import SQLiteStore
from standardrag.tree_ingest import TreeIngestor
from standardrag.tree_query import TreeQueryService
from standardrag.vector_store import MemoryVectorStore


class FixedEmbeddingClient:
    """Embedding client with deterministic vectors based on marker tokens in text.

    This test is designed to verify that only the single best-matching summary
    is allowed to boost chunks.
    """

    def __init__(self):
        self.dim = 2
        self.model = "fixed"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_text(t) for t in texts]

    def embed_text(self, text: str) -> list[float]:
        # Query
        if text.strip() == "QUERY":
            return [1.0, 0.0]

        # Summaries
        if "SUM_A" in text:
            return [1.0, 0.0]  # sim=1.0
        if "SUM_B" in text:
            return [0.99, 0.1]  # sim ~ 0.99

        # Chunks
        if "CHUNK_A" in text:
            return [0.70, 0.714142842]  # normalized-ish
        if "CHUNK_B" in text:
            return [0.71, 0.704201141]  # normalized-ish

        # Default: orthogonal
        return [0.0, 1.0]


def test_tree_query_summary_boost_uses_only_top1_summary(tmp_path: Path):
    store = SQLiteStore(tmp_path / "db.sqlite")
    vectors = MemoryVectorStore()
    embedder = FixedEmbeddingClient()

    # Two level-2 sections (1.1 and 2.1) each with one leaf chunk.
    # We plant marker tokens so the embedding client can control similarities.
    markdown = """# 1. Chapter

## 1.1 Section SUM_A

1.1.1 Leaf

CHUNK_A

# 2. Chapter

## 2.1 Section SUM_B

2.1.1 Leaf

CHUNK_B
"""

    TreeIngestor(store, vectors, embedder, max_chunk_tokens=200, overlap_tokens=20).ingest_markdown(
        markdown,
        source_path="EXAMPLE.fixed.md",
        replace_existing=True,
    )

    service = TreeQueryService(store, vectors, embedder)

    # Without boost, CHUNK_B is slightly closer to QUERY than CHUNK_A.
    # With boost and top1 summary-only rule, only SUM_A should be active,
    # so CHUNK_A should move ahead of CHUNK_B.
    result = service.query("QUERY", standard_id="standard::EXAMPLE", top_k=8, expand=False)

    assert len(result.hits) >= 2
    top2 = [result.hits[0].section_number, result.hits[1].section_number]
    assert top2 == ["1.1.1", "2.1.1"]
