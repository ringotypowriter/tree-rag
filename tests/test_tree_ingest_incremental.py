from __future__ import annotations

from pathlib import Path

from standardrag.db import SQLiteStore
from standardrag.tree_ingest import TreeIngestor
from standardrag.vector_store import MemoryVectorStore


class CountingEmbeddingClient:
    def __init__(self, dim: int = 8, model: str = "counting"):
        self.dim = dim
        self.model = model
        self.calls: list[int] = []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(len(texts))
        return [[0.0] * self.dim for _ in texts]

    def embed_text(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]


def test_tree_ingest_incremental_skips_unchanged_embeddings(tmp_path: Path):
    store = SQLiteStore(tmp_path / "db.sqlite")
    vectors = MemoryVectorStore()
    embedder = CountingEmbeddingClient(dim=8)

    markdown = """# 1. Chapter

## 1.1 Section

1.1.1 Leaf A

Text A.
"""

    ingestor = TreeIngestor(store, vectors, embedder, max_chunk_tokens=200, overlap_tokens=20)
    ingestor.ingest_markdown(markdown, source_path="EXAMPLE.fixed.md", replace_existing=True)
    # 1 chunk + 1 section summary (only level-2 non-leaf: 1.1)
    assert embedder.calls == [1, 1]

    # Re-ingest identical content without replace: should not re-embed chunks or summaries.
    ingestor.ingest_markdown(markdown, source_path="EXAMPLE.fixed.md", replace_existing=False)
    assert embedder.calls == [1, 1]
    assert len(vectors.rows) == 2


def test_tree_ingest_incremental_prunes_removed_chunks_and_vectors(tmp_path: Path):
    store = SQLiteStore(tmp_path / "db.sqlite")
    vectors = MemoryVectorStore()
    embedder = CountingEmbeddingClient(dim=8)

    markdown_v1 = """# 1. Chapter

## 1.1 Section

1.1.1 Leaf A

Text A.

1.1.2 Leaf B

Text B.
"""

    markdown_v2 = """# 1. Chapter

## 1.1 Section

1.1.1 Leaf A

Text A.
"""

    ingestor = TreeIngestor(store, vectors, embedder, max_chunk_tokens=200, overlap_tokens=20)
    ingestor.ingest_markdown(markdown_v1, source_path="EXAMPLE.fixed.md", replace_existing=True)
    # 2 chunks + 1 section summary (only level-2 non-leaf: 1.1)
    assert embedder.calls == [2, 1]
    assert len(vectors.rows) == 3

    # Remove one leaf; incremental ingest should delete stale vector and not re-embed unchanged leaf.
    ingestor.ingest_markdown(markdown_v2, source_path="EXAMPLE.fixed.md", replace_existing=False)
    # Summaries are derived from subtree content, so removing a leaf changes the summaries
    # and triggers a re-embed for the affected ancestor summaries.
    assert embedder.calls == [2, 1, 1]
    assert len(vectors.rows) == 2

    sections = store.list_sections(standard_id="standard::EXAMPLE")
    assert {s["number"] for s in sections} == {"1", "1.1", "1.1.1"}

    chunks = store.list_chunks(standard_id="standard::EXAMPLE")
    assert len(chunks) == 1
    chunk_section = store.get_section(chunks[0]["section_id"])
    assert chunk_section is not None
    assert chunk_section["number"] == "1.1.1"
