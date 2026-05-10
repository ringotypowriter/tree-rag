from __future__ import annotations

from pathlib import Path

from standardrag.db import SQLiteStore
from standardrag.embeddings import HashEmbeddingClient
from standardrag.tree_ingest import TreeIngestor
from standardrag.tree_query_eval import evaluate_tree_golden_cases, load_golden_cases
from standardrag.vector_store import MemoryVectorStore


def test_tree_query_eval_marks_case_passed(tmp_path: Path):
    store = SQLiteStore(tmp_path / "db.sqlite")
    vectors = MemoryVectorStore()
    embedder = HashEmbeddingClient(dim=32)

    markdown = """# 1. Chapter

1.1 Section

1.1.1 Leaf

U = ku_c and k = 2 gives 95%.
"""

    TreeIngestor(store, vectors, embedder, max_chunk_tokens=200, overlap_tokens=20).ingest_markdown(
        markdown,
        source_path="S.fixed.md",
        replace_existing=True,
    )

    cases_path = tmp_path / "cases.json"
    cases_path.write_text(
        """[
  {
    \"id\": \"c1\",
    \"standard\": \"S\",
    \"question\": \"k=2 对应什么\",
    \"expect_section_numbers_any\": [\"1.1.1\"],
    \"must_contain_all\": [\"k = 2\", \"95%\"]
  }
]""",
        encoding="utf-8",
    )

    report = evaluate_tree_golden_cases(store, vectors, embedder, load_golden_cases(cases_path), top_k=3)
    assert report["passed"] is True
    assert report["cases"][0]["passed"] is True
