from __future__ import annotations

from fastapi.testclient import TestClient

from standardrag.api import create_app
from standardrag.service import StandardRAG

from fakes import FakeLLM


def test_api_upload_status_and_delete_generated_entries(store, vector_store, embedder, fixture_markdown):
    service = StandardRAG(store, vector_store=vector_store, llm=FakeLLM(), embedder=embedder)
    client = TestClient(create_app(service))

    upload_response = client.post(
        "/ingest/upload",
        files={"file": ("uploaded.md", fixture_markdown.encode("utf-8"), "text/markdown")},
    )
    standard_id = upload_response.json()["standard_id"]
    status_response = client.get("/ingest/status")
    delete_response = client.delete(f"/standards/{standard_id}", params={"delete_generated_entries": True})

    assert upload_response.status_code == 200
    assert status_response.status_code == 200
    assert status_response.json()[0]["section_count"] == 6
    assert delete_response.status_code == 200
    assert delete_response.json()["deleted_generated_entries"] is True
    assert client.get("/standards").json() == []


def test_api_reindex_standard_rebuilds_vectors(store, vector_store, embedder, fixture_markdown):
    service = StandardRAG(store, vector_store=vector_store, llm=FakeLLM(), embedder=embedder)
    client = TestClient(create_app(service))
    upload_response = client.post(
        "/ingest/upload",
        files={"file": ("uploaded.md", fixture_markdown.encode("utf-8"), "text/markdown")},
    )
    standard_id = upload_response.json()["standard_id"]
    vector_store.delete_by_standard(standard_id)

    reindex_response = client.post(f"/standards/{standard_id}/reindex")

    assert reindex_response.status_code == 200
    assert reindex_response.json()["standard_id"] == standard_id
    assert reindex_response.json()["indexed_count"] > 0
    assert vector_store.rows
