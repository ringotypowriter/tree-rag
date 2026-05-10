from __future__ import annotations

from standardrag.embeddings import HashEmbeddingClient
from standardrag.vector_store import LanceDBVectorStore


def test_lancedb_unified_vector_table_roundtrip(tmp_path):
    embedder = HashEmbeddingClient(dim=16)
    store = LanceDBVectorStore(tmp_path / "lancedb", dim=16)

    indexed = store.upsert_records(
        [
            {
                "id": "vector::chunk::1",
                "object_type": "chunk",
                "object_id": "chunk::1",
                "standard_id": "standard::s",
                "section_id": "section::s::1",
                "text": "B 类标准不确定度 u_B = a / k",
                "metadata": {"kind": "test"},
            }
        ],
        embedder,
    )
    hits = store.search(embedder.embed_text("B 类标准不确定度"), top_k=1)

    assert indexed == 1
    assert hits[0]["object_type"] == "chunk"
    assert hits[0]["object_id"] == "chunk::1"


class _FixedEmbeddingClient:
    def __init__(self, mapping: dict[str, list[float]], dim: int):
        self.mapping = mapping
        self.dim = dim
        self.model = "fixed"

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_text(t) for t in texts]

    def embed_text(self, text: str) -> list[float]:
        vec = self.mapping[text]
        assert len(vec) == self.dim
        return vec


def test_lancedb_delete_by_standard_removes_matching_vectors(tmp_path):
    embedder = HashEmbeddingClient(dim=16)
    store = LanceDBVectorStore(tmp_path / "lancedb", dim=16)
    store.upsert_records(
        [
            {
                "id": "vector::chunk::1",
                "object_type": "chunk",
                "object_id": "chunk::1",
                "standard_id": "standard::delete",
                "section_id": "section::delete::1",
                "text": "delete me",
                "metadata": {},
            },
            {
                "id": "vector::chunk::2",
                "object_type": "chunk",
                "object_id": "chunk::2",
                "standard_id": "standard::keep",
                "section_id": "section::keep::1",
                "text": "keep me",
                "metadata": {},
            },
        ],
        embedder,
    )

    deleted = store.delete_by_standard("standard::delete")
    hits = store.search(embedder.embed_text("keep me"), top_k=2)

    assert deleted == 1
    assert [hit["standard_id"] for hit in hits] == ["standard::keep"]


def test_lancedb_search_uses_cosine_distance(tmp_path):
    # Construct a case where l2 and cosine give different nearest neighbors.
    # query = [1, 0]
    # doc_a = [10, 0]  -> cosine=1.0, l2 distance=9
    # doc_b = [0.9, 0.1] -> cosine~0.994, l2 distance~0.141
    # With cosine, A should rank ahead of B.
    mapping = {
        "doc_a": [10.0, 0.0],
        "doc_b": [0.9, 0.1],
    }
    embedder = _FixedEmbeddingClient(mapping=mapping, dim=2)
    store = LanceDBVectorStore(tmp_path / "lancedb", dim=2)

    store.upsert_records(
        [
            {
                "id": "vector::chunk::a",
                "object_type": "chunk",
                "object_id": "chunk::a",
                "standard_id": "standard::s",
                "section_id": "section::s::a",
                "text": "doc_a",
                "metadata": {},
            },
            {
                "id": "vector::chunk::b",
                "object_type": "chunk",
                "object_id": "chunk::b",
                "standard_id": "standard::s",
                "section_id": "section::s::b",
                "text": "doc_b",
                "metadata": {},
            },
        ],
        embedder,
    )

    hits = store.search([1.0, 0.0], top_k=2)
    assert [h["object_id"] for h in hits] == ["chunk::a", "chunk::b"]
