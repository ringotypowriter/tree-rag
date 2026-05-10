from __future__ import annotations

from fastapi.testclient import TestClient

from standardrag.api import create_app
from standardrag.service import StandardRAG
from standardrag.tree_ingest import TreeIngestor

from fakes import FakeLLM


def test_api_query_tree_returns_hits(store, vector_store, embedder):
    # Prepare a tiny tree-ingested standard so /query-tree has sections + leaf chunks.
    markdown = """1 Demo Standard

1.1 Alpha

1.1.1 Leaf

unique_token_alpha

1.2 Beta

1.2.1 Leaf

unique_token_beta
"""

    TreeIngestor(store, vector_store, embedder, max_chunk_tokens=200, overlap_tokens=20).ingest_markdown(
        markdown,
        source_path="DEMO.fixed.md",
        replace_existing=True,
    )

    service = StandardRAG(store, vector_store=vector_store, llm=FakeLLM(), embedder=embedder)
    client = TestClient(create_app(service))

    resp = client.post(
        "/query-tree",
        json={
            "question": "unique_token_alpha",
            "standard_id": "standard::DEMO",
            "top_k": 4,
            "expand": True,
        },
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["standard_id"] == "standard::DEMO"
    assert body["hits"]
    assert any(hit["section_number"] == "1.1.1" for hit in body["hits"])
