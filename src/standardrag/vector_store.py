from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Protocol, cast

import lancedb
import pyarrow as pa

from standardrag.constants import VECTOR_TABLE_NAME
from standardrag.db import utc_now
from standardrag.embeddings import EmbeddingClient


class VectorStore(Protocol):
    def upsert_records(self, records: list[dict[str, Any]], embedder: EmbeddingClient) -> int:
        ...

    def search(self, vector: list[float], top_k: int, *, where: str | None = None) -> list[dict[str, Any]]:
        ...

    def delete_ids(self, vector_ids: list[str]) -> None:
        ...

    def delete_by_standard(self, standard_id: str) -> int:
        ...


class LanceDBVectorStore:
    def __init__(self, path: Path | str, dim: int):
        self.path = Path(path)
        self.dim = dim
        self.path.mkdir(parents=True, exist_ok=True)
        self.db = lancedb.connect(str(self.path))
        self.table = self._open_or_create_table()

    def upsert_records(self, records: list[dict[str, Any]], embedder: EmbeddingClient) -> int:
        if not records:
            return 0
        self.delete_ids([record["id"] for record in records])
        vectors = embedder.embed_texts([record["text"] for record in records])
        now = utc_now()
        rows = []
        for record, vector in zip(records, vectors, strict=True):
            if len(vector) != self.dim:
                raise ValueError(f"vector dimension mismatch: expected {self.dim}, got {len(vector)}")
            rows.append(
                {
                    "id": record["id"],
                    "object_type": record["object_type"],
                    "object_id": record["object_id"],
                    "standard_id": record["standard_id"],
                    "section_id": record.get("section_id"),
                    "text": record["text"],
                    "vector": vector,
                    "metadata": json.dumps(record.get("metadata", {}), ensure_ascii=False, sort_keys=True),
                    "updated_at": now,
                }
            )
        self.table.add(rows)
        return len(rows)

    def search(self, vector: list[float], top_k: int, *, where: str | None = None) -> list[dict[str, Any]]:
        if len(vector) != self.dim:
            raise ValueError(f"query vector dimension mismatch: expected {self.dim}, got {len(vector)}")
        q = cast(Any, self.table.search(vector)).distance_type("cosine")
        if where:
            q = q.where(where)
        rows = q.limit(top_k).to_list()
        return [dict(row) for row in rows]

    def delete_ids(self, vector_ids: list[str]) -> None:
        if not vector_ids:
            return
        quoted = ", ".join(_quote_sql(value) for value in vector_ids)
        self.table.delete(f"id IN ({quoted})")

    def delete_by_standard(self, standard_id: str) -> int:
        before = self.table.count_rows()
        self.table.delete(f"standard_id = {_quote_sql(standard_id)}")
        return before - self.table.count_rows()

    def _open_or_create_table(self):
        table_names = {str(table) for table in self.db.list_tables().tables}
        if VECTOR_TABLE_NAME in table_names:
            return self.db.open_table(VECTOR_TABLE_NAME)
        schema = pa.schema(
            [
                pa.field("id", pa.string()),
                pa.field("object_type", pa.string()),
                pa.field("object_id", pa.string()),
                pa.field("standard_id", pa.string()),
                pa.field("section_id", pa.string()),
                pa.field("text", pa.string()),
                pa.field("vector", pa.list_(pa.float32(), self.dim)),
                pa.field("metadata", pa.string()),
                pa.field("updated_at", pa.string()),
            ]
        )
        return self.db.create_table(VECTOR_TABLE_NAME, schema=schema)


class MemoryVectorStore:
    def __init__(self):
        self.rows: dict[str, dict[str, Any]] = {}

    def upsert_records(self, records: list[dict[str, Any]], embedder: EmbeddingClient) -> int:
        vectors = embedder.embed_texts([record["text"] for record in records])
        now = utc_now()
        for record, vector in zip(records, vectors, strict=True):
            self.rows[record["id"]] = {
                **record,
                "vector": vector,
                "metadata": json.dumps(record.get("metadata", {}), ensure_ascii=False, sort_keys=True),
                "updated_at": now,
            }
        return len(records)

    def search(self, vector: list[float], top_k: int, *, where: str | None = None) -> list[dict[str, Any]]:
        scored = []
        for row in self.rows.values():
            if where:
                m = re.fullmatch(r"\s*object_type\s*=\s*'([^']+)'\s*", where)
                if m and row.get("object_type") != m.group(1):
                    continue
            score = _cosine(vector, row["vector"])
            scored.append({**row, "_distance": 1.0 - score})
        scored.sort(key=lambda row: row["_distance"])
        return scored[:top_k]

    def delete_ids(self, vector_ids: list[str]) -> None:
        for vector_id in vector_ids:
            self.rows.pop(vector_id, None)

    def delete_by_standard(self, standard_id: str) -> int:
        vector_ids = [row["id"] for row in self.rows.values() if row["standard_id"] == standard_id]
        self.delete_ids(vector_ids)
        return len(vector_ids)


def _dot(left: list[float], right: list[float]) -> float:
    return float(sum(a * b for a, b in zip(left, right, strict=True)))


def _cosine(left: list[float], right: list[float]) -> float:
    # Cosine similarity with safe normalization.
    dot = _dot(left, right)
    left_norm = sum(a * a for a in left) ** 0.5
    right_norm = sum(b * b for b in right) ** 0.5
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return float(dot / (left_norm * right_norm))


def _quote_sql(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"
