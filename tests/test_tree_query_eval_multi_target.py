from __future__ import annotations

from pathlib import Path

from standardrag.db import SQLiteStore
from standardrag.embeddings import HashEmbeddingClient
from standardrag.tree_ingest import TreeIngestor
from standardrag.tree_query_eval import evaluate_tree_golden_cases, load_golden_cases
from standardrag.vector_store import MemoryVectorStore


def test_tree_query_eval_supports_expected_any_targets(tmp_path: Path):
    store = SQLiteStore(tmp_path / "db.sqlite")
    vectors = MemoryVectorStore()
    embedder = HashEmbeddingClient(dim=32)

    TreeIngestor(store, vectors, embedder, max_chunk_tokens=200, overlap_tokens=20).ingest_markdown(
        """# 1. A\n\n1.1.1 Apple\n\nfoo bar\n""",
        source_path="STD1.fixed.md",
        replace_existing=True,
    )
    TreeIngestor(store, vectors, embedder, max_chunk_tokens=200, overlap_tokens=20).ingest_markdown(
        """# 1. B\n\n1.1.1 Banana\n\nbaz qux\n""",
        source_path="STD2.fixed.md",
        replace_existing=True,
    )

    cases_path = tmp_path / "cases.json"
    cases_path.write_text(
        """[
  {
    \"id\": \"c1\",
    \"question\": \"banana\",
    \"expected_any\": [
      {
        \"standard\": \"STD2\",
        \"expect_section_numbers_any\": [\"1.1.1\"],
        \"must_contain_all\": [\"baz\"]
      }
    ]
  }
]""",
        encoding="utf-8",
    )

    report = evaluate_tree_golden_cases(store, vectors, embedder, load_golden_cases(cases_path), top_k=3)
    assert report["passed"] is True
    assert report["cases"][0]["passed"] is True
