from __future__ import annotations

from pathlib import Path

from standardrag.db import SQLiteStore
from standardrag.tree_ingest import TreeIngestor
from standardrag.tree_query import TreeQueryService
from standardrag.vector_store import MemoryVectorStore


class FixedEmbeddingClient:
    def __init__(self):
        self.dim = 2
        self.model = "fixed"

    def embed_text(self, text: str) -> list[float]:
        t = text.strip()
        if t == "QUERY":
            return [1.0, 0.0]

        # 4 seed sections (best)
        if "chunk_s1" in t:
            return [0.95, 0.05]
        if "chunk_s2" in t:
            return [0.90, 0.10]
        if "chunk_s3" in t:
            return [0.85, 0.15]
        if "chunk_s4" in t:
            return [0.80, 0.20]

        # 8 filler chunks that outrank the neighbor
        for i in range(1, 9):
            if f"chunk_fill_{i}" in t:
                return [0.79 - i * 0.01, 0.21 + i * 0.01]

        # Neighbor chunk: rank lower than top-12 so it won't appear in seed list unless expanded.
        if "chunk_neighbor" in t:
            return [0.50, 0.50]

        return [0.0, 1.0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_text(t) for t in texts]


def test_expand_processes_top_k_seed_sections(tmp_path: Path):
    store = SQLiteStore(tmp_path / "db.sqlite")
    vectors = MemoryVectorStore()
    embedder = FixedEmbeddingClient()

    # We create > seed_k chunks (seed_k = top_k*3 = 12 when top_k=4).
    # The neighbor chunk is deliberately ranked below the top-12 chunk hits.
    # NOTE: we intentionally avoid leading "#" markdown headers here so this test
    # doesn't depend on header parsing quirks.
    markdown = """1 Chapter Title

1.1 SecA

1.1.1 Leaf

chunk_s1

1.2 SecB

1.2.1 Leaf

chunk_s2

1.3 SecC

1.3.1 Leaf

chunk_s3

1.4 SecD

1.4.1 Leaf D1

chunk_s4

1.4.2 Leaf D2

chunk_neighbor

1.5 FillSec

1.5.1 Leaf

chunk_fill_1

1.5.2 Leaf

chunk_fill_2

1.5.3 Leaf

chunk_fill_3

1.5.4 Leaf

chunk_fill_4

1.5.5 Leaf

chunk_fill_5

1.5.6 Leaf

chunk_fill_6

1.5.7 Leaf

chunk_fill_7

1.5.8 Leaf

chunk_fill_8
"""

    TreeIngestor(store, vectors, embedder, max_chunk_tokens=200, overlap_tokens=20).ingest_markdown(
        markdown,
        source_path="EXAMPLE.fixed.md",
        replace_existing=True,
    )

    service = TreeQueryService(store, vectors, embedder)

    # With top_k=4, expansion should process the top-4 seed sections.
    # That includes 1.4.1, so we should pull in its sibling 1.4.2 even though
    # 1.4.2's chunk is ranked below seed_k.
    res = service.query(
        "QUERY",
        standard_id="standard::EXAMPLE",
        top_k=4,
        expand=True,
        neighbor_hops=1,
        sibling_full_threshold=6,
        up_hops=0,
        expansion_token_budget=800,
    )

    nums = [h.section_number for h in res.hits]
    assert "1.4.2" in nums
