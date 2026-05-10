from __future__ import annotations

from pathlib import Path

from standardrag.db import SQLiteStore
from standardrag.embeddings import HashEmbeddingClient
from standardrag.tree_ingest import TreeIngestor
from standardrag.tree_query_eval import evaluate_tree_golden_cases, load_golden_cases
from standardrag.vector_store import MemoryVectorStore


def test_tree_query_eval_enforces_rank_max(tmp_path: Path):
    store = SQLiteStore(tmp_path / "db.sqlite")
    vectors = MemoryVectorStore()
    embedder = HashEmbeddingClient(dim=8)

    # Two leaves: we will set up the query to match leaf B better than leaf A.
    markdown = """# 1. Chapter

## 1.1 Section

1.1.1 Leaf A

alpha alpha alpha.

1.1.2 Leaf B

beta beta beta.
"""

    ingestor = TreeIngestor(store, vectors, embedder, max_chunk_tokens=200, overlap_tokens=20)
    ingestor.ingest_markdown(markdown, source_path="EXAMPLE.fixed.md", replace_existing=True)

    # Craft a golden case that expects Leaf A, but with a very strict rank_max.
    golden_path = tmp_path / "gold.json"
    golden_path.write_text(
        """
[
  {
    "id": "RANK-1",
    "question": "beta",
    "expected_any": [
      {
        "standard": "EXAMPLE",
        "expect_section_numbers_any": ["1.1.1"],
        "must_contain_all": [],
        "must_contain_any": [],
        "expect_rank_max": 1
      }
    ]
  }
]
""".strip(),
        encoding="utf-8",
    )

    cases = load_golden_cases(golden_path)
    report = evaluate_tree_golden_cases(store, vectors, embedder, cases, top_k=8)

    assert report["passed"] is False
    case = report["cases"][0]
    assert case["passed"] is False
    target = case["targets"][0]
    assert target["expect_rank_max"] == 1
    assert target["rank_ok"] is False
    assert target["first_expected_rank"] is None or target["first_expected_rank"] > 1
