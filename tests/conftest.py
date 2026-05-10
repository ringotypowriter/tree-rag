from __future__ import annotations

from pathlib import Path

import pytest

from standardrag.db import SQLiteStore
from standardrag.embeddings import HashEmbeddingClient
from standardrag.vector_store import MemoryVectorStore


@pytest.fixture
def fixture_markdown() -> str:
    return Path("tests/fixtures/jjf_1059_1_2012_truncated.md").read_text(encoding="utf-8")


@pytest.fixture
def store(tmp_path: Path) -> SQLiteStore:
    sqlite = SQLiteStore(tmp_path / "standardrag.sqlite")
    sqlite.init_db()
    return sqlite


@pytest.fixture
def embedder() -> HashEmbeddingClient:
    return HashEmbeddingClient(dim=32)


@pytest.fixture
def vector_store() -> MemoryVectorStore:
    return MemoryVectorStore()
