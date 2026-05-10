from __future__ import annotations

from pathlib import Path

from standardrag.db import SQLiteStore
from standardrag.embeddings import HashEmbeddingClient
from standardrag.tree_ingest import TreeIngestor
from standardrag.vector_store import MemoryVectorStore


def test_tree_ingest_stores_sections_and_only_leaf_chunks(tmp_path: Path):
    store = SQLiteStore(tmp_path / "db.sqlite")
    vectors = MemoryVectorStore()
    embedder = HashEmbeddingClient(dim=32)

    markdown = """# 1. Chapter

## 1.1 Section

1.1.1 Leaf A

Text A.

1.1.2 Leaf B

Text B.
"""

    ingestor = TreeIngestor(store, vectors, embedder, max_chunk_tokens=200, overlap_tokens=20)
    result = ingestor.ingest_markdown(markdown, source_path="EXAMPLE.fixed.md", replace_existing=True)

    assert result.section_count == 4
    assert result.leaf_section_count == 2
    assert result.chunk_count == 2

    sections = store.list_sections(standard_id=result.standard_id)
    assert {section["number"] for section in sections} == {"1", "1.1", "1.1.1", "1.1.2"}

    chunks = store.list_chunks(standard_id=result.standard_id)
    chunk_sections = [store.get_section(chunk["section_id"]) for chunk in chunks]
    assert all(section is not None for section in chunk_sections)
    assert {section["number"] for section in chunk_sections if section is not None} == {"1.1.1", "1.1.2"}


def test_tree_ingest_builds_only_level2_section_summaries(tmp_path: Path):
    store = SQLiteStore(tmp_path / "db.sqlite")
    vectors = MemoryVectorStore()
    embedder = HashEmbeddingClient(dim=32)

    markdown = """# 1. Chapter

## 1.1 Section

1.1.1 Leaf A

Text A.
"""

    ingestor = TreeIngestor(store, vectors, embedder, max_chunk_tokens=200, overlap_tokens=20)
    result = ingestor.ingest_markdown(markdown, source_path="EXAMPLE.fixed.md", replace_existing=True)

    summaries = store.list_section_summaries(standard_id=result.standard_id)
    # Only build summaries for level-2 ancestors (x.y). Do not build for level-1 (x).
    assert {row["section_id"] for row in summaries} == {"section::EXAMPLE::1.1"}



