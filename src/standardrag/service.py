from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from standardrag.config import Settings, load_settings
from standardrag.db import SQLiteStore, utc_now
from standardrag.embeddings import EmbeddingClient, OpenAICompatibleEmbeddingClient
from standardrag.ids import edge_id, node_id, short_hash
from standardrag.ingest import IngestResult, Ingestor
from standardrag.llm import LLMClient, OpenAICompatibleLLM
from standardrag.parser import parse_markdown_standard
from standardrag.query import EvidenceScope, ProcedureScope, QueryResult, QueryService
from standardrag.vector_store import LanceDBVectorStore, VectorStore

MARKDOWN_SUFFIXES = {".md", ".markdown"}


class StandardRAG:
    def __init__(
        self,
        store: SQLiteStore,
        *,
        settings: Settings | None = None,
        vector_store: VectorStore | None = None,
        llm: LLMClient | None = None,
        embedder: EmbeddingClient | None = None,
    ):
        self.store = store
        self.settings = settings
        self.vector_store = vector_store
        self.llm = llm
        self.embedder = embedder

    @classmethod
    def from_env(cls, start: Path | None = None, require_clients: bool = False) -> "StandardRAG":
        settings = load_settings(start)
        store = SQLiteStore(settings.db_path)
        service = cls(store, settings=settings)
        if require_clients:
            service.ensure_runtime_clients()
        return service

    def init_db(self) -> None:
        self.store.init_db()

    def ensure_runtime_clients(self, require_llm: bool = True) -> None:
        settings = self.settings
        if require_llm and self.llm is None:
            if settings is None:
                raise ValueError("settings are required to create runtime clients")
            self.llm = OpenAICompatibleLLM(settings)
        if self.embedder is None:
            if settings is None:
                raise ValueError("settings are required to create embedding clients")
            self.embedder = OpenAICompatibleEmbeddingClient(settings)
        if self.vector_store is None:
            if settings is None:
                raise ValueError("settings are required to create embedding clients")
            embedder = self.embedder
            if embedder is None:
                raise RuntimeError("embedding client was not initialized")
            self.vector_store = LanceDBVectorStore(settings.lancedb_path, embedder.dim)

    def _ingest_clients(self) -> tuple[VectorStore, LLMClient, EmbeddingClient]:
        self.ensure_runtime_clients(require_llm=True)
        if self.vector_store is None or self.llm is None or self.embedder is None:
            raise RuntimeError("runtime clients were not initialized")
        return self.vector_store, self.llm, self.embedder

    def _query_clients(self) -> tuple[VectorStore, EmbeddingClient]:
        self.ensure_runtime_clients(require_llm=False)
        if self.vector_store is None or self.embedder is None:
            raise RuntimeError("embedding clients were not initialized")
        return self.vector_store, self.embedder

    def ingest_file(
        self,
        path: Path,
        *,
        global_stitching: bool = True,
        replace_existing: bool = False,
        extract_workers: int | None = None,
        chunk_max_chars: int | None = None,
    ) -> IngestResult:
        markdown = path.read_text(encoding="utf-8")
        return self.ingest_markdown(
            markdown,
            source_path=str(path),
            global_stitching=global_stitching,
            replace_existing=replace_existing,
            extract_workers=extract_workers,
            chunk_max_chars=chunk_max_chars,
        )

    def ingest_uploaded_markdown(
        self,
        filename: str,
        content: bytes,
        *,
        global_stitching: bool = True,
        replace_existing: bool = False,
        extract_workers: int | None = None,
        chunk_max_chars: int | None = None,
    ) -> IngestResult:
        upload_path = self.save_uploaded_markdown(filename, content)
        return self.ingest_file(
            upload_path,
            global_stitching=global_stitching,
            replace_existing=replace_existing,
            extract_workers=extract_workers,
            chunk_max_chars=chunk_max_chars,
        )

    def save_uploaded_markdown(self, filename: str, content: bytes) -> Path:
        if not filename:
            raise ValueError("uploaded Markdown filename is required")
        safe_name = _safe_upload_name(filename)
        suffix = Path(safe_name).suffix.lower()
        if suffix not in MARKDOWN_SUFFIXES:
            raise ValueError("uploaded document must be a Markdown file ending in .md or .markdown")
        markdown = content.decode("utf-8")
        digest = short_hash(markdown)
        upload_dir = self.upload_dir()
        upload_dir.mkdir(parents=True, exist_ok=True)
        path = upload_dir / f"{Path(safe_name).stem}-{digest}{suffix}"
        path.write_text(markdown, encoding="utf-8")
        return path

    def upload_dir(self) -> Path:
        if self.settings is not None:
            return self.settings.db_path.parent / "uploads"
        return self.store.path.parent / "uploads"

    def ingest_markdown(
        self,
        markdown: str,
        source_path: str = "",
        *,
        global_stitching: bool = True,
        replace_existing: bool = False,
        extract_workers: int | None = None,
        chunk_max_chars: int | None = None,
    ) -> IngestResult:
        vector_store, llm, embedder = self._ingest_clients()
        settings = self.settings
        if replace_existing:
            standard_id = parse_markdown_standard(markdown, source_path=source_path).id
            self.delete_standard(standard_id, delete_generated_entries=True, delete_source_file=False)
        ingestor = Ingestor(
            self.store,
            vector_store,
            llm,
            embedder,
            extract_workers=extract_workers or (settings.extract_workers if settings else 4),
            retry_max_attempts=settings.retry_max_attempts if settings else 3,
            retry_backoff_seconds=settings.retry_backoff_seconds if settings else 0.5,
            chunk_max_chars=chunk_max_chars or 1800,
            global_stitching=global_stitching,
        )
        return ingestor.ingest_markdown(markdown, source_path=source_path)

    def query(
        self,
        question: str,
        top_k: int = 8,
        debug: bool = False,
        scope: EvidenceScope = "local",
        hops: int = 3,
        procedure_scope: ProcedureScope | None = None,
    ) -> QueryResult:
        vector_store, embedder = self._query_clients()
        return QueryService(self.store, vector_store, embedder).query(
            question,
            top_k=top_k,
            debug=debug,
            scope=scope,
            hops=hops,
            procedure_scope=procedure_scope,
        )

    def list_standards(self) -> list[dict[str, Any]]:
        self.store.init_db()
        return self.store.list_standards()

    def ingest_status(self) -> list[dict[str, Any]]:
        self.store.init_db()
        return self.store.ingest_status()

    def list_sections(self, standard_id: str) -> list[dict[str, Any]]:
        self.store.init_db()
        return self.store.list_sections(standard_id=standard_id)

    def graph(
        self,
        *,
        standard_id: str | None = None,
        section_id: str | None = None,
        node_type: str | None = None,
        edge_type: str | None = None,
        query: str | None = None,
        graph_mode: str = "semantic",
    ) -> dict[str, Any]:
        self.store.init_db()
        semantic_nodes = [
            {**node, "kind": "semantic"}
            for node in self.store.list_nodes(
                standard_id=standard_id,
                section_id=section_id,
                node_type=node_type,
                query=query,
            )
        ]
        semantic_edges = [
            {**edge, "kind": "semantic"}
            for edge in self.store.list_edges(
                standard_id=standard_id,
                section_id=section_id,
                edge_type=edge_type,
                query=query,
            )
        ]
        if graph_mode == "semantic":
            return {"nodes": semantic_nodes, "edges": semantic_edges}
        if graph_mode not in {"world_tree", "hybrid"}:
            raise ValueError(f"unsupported graph mode: {graph_mode}")
        display_nodes, display_edges = self._world_tree_display_graph(standard_id, section_id, semantic_nodes)
        return {
            "nodes": [*display_nodes, *semantic_nodes],
            "edges": [*display_edges, *(semantic_edges if graph_mode == "hybrid" else [])],
        }

    def _world_tree_display_graph(
        self,
        standard_id: str | None,
        section_id: str | None,
        semantic_nodes: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        standards = [standard for standard in self.store.list_standards() if standard_id is None or standard["id"] == standard_id]
        if not standards:
            return [], []
        selected_section_ids = {section_id} if section_id else None
        sections = [
            section
            for standard in standards
            for section in self.store.list_sections(standard_id=standard["id"])
            if selected_section_ids is None or section["id"] in selected_section_ids
        ]
        section_ids = {section["id"] for section in sections}
        semantic_section_ids = {node["section_id"] for node in semantic_nodes}
        nodes: list[dict[str, Any]] = [
            {
                "id": _display_standard_id(standard["id"]),
                "name": standard["title"],
                "type": "standard",
                "kind": "display",
                "display_type": "standard",
                "standard_id": standard["id"],
                "section_id": None,
                "evidence": standard.get("source_path", ""),
            }
            for standard in standards
        ]
        nodes.extend(
            {
                "id": _display_section_id(section["id"]),
                "name": _section_display_name(section),
                "type": "section",
                "kind": "display",
                "display_type": "section",
                "standard_id": section["standard_id"],
                "section_id": section["id"],
                "evidence": section.get("text", ""),
            }
            for section in sections
        )
        edges: list[dict[str, Any]] = []
        for section in sections:
            source_id = _display_section_id(section["parent_id"]) if section.get("parent_id") in section_ids else _display_standard_id(section["standard_id"])
            edges.append(_display_edge(source_id, _display_section_id(section["id"]), "contains", "section branch"))
        for node in semantic_nodes:
            if node["section_id"] in section_ids or node["section_id"] in semantic_section_ids:
                edges.append(_display_edge(_display_section_id(node["section_id"]), node["id"], "contains", "semantic leaf"))
        return nodes, edges

    def evidence(self, evidence_id: str) -> dict[str, Any] | None:
        self.store.init_db()
        return self.store.get_evidence(evidence_id)

    def create_node(self, values: dict[str, Any], edited_by: str = "user") -> dict[str, Any]:
        self.store.init_db()
        if "id" not in values or not values["id"]:
            local_id = f"manual-{short_hash(values['name'] + utc_now())}"
            values["id"] = node_id(values.get("chunk_id") or values["section_id"], local_id)
        return self.store.create_node(values, edited_by=edited_by)

    def update_node(self, node_id_value: str, updates: dict[str, Any], edited_by: str = "user") -> dict[str, Any]:
        self.store.init_db()
        return self.store.update_node(node_id_value, updates, edited_by=edited_by)

    def delete_node(self, node_id_value: str, edited_by: str = "user") -> None:
        self.store.init_db()
        self.store.delete_node(node_id_value, edited_by=edited_by)

    def create_edge(self, values: dict[str, Any], edited_by: str = "user") -> dict[str, Any]:
        self.store.init_db()
        if "id" not in values or not values["id"]:
            values["id"] = edge_id(
                values.get("chunk_id") or values["section_id"],
                values["source_id"],
                values["target_id"],
                values["edge_type"],
                values.get("label", ""),
            )
        return self.store.create_edge(values, edited_by=edited_by)

    def update_edge(self, edge_id_value: str, updates: dict[str, Any], edited_by: str = "user") -> dict[str, Any]:
        self.store.init_db()
        return self.store.update_edge(edge_id_value, updates, edited_by=edited_by)

    def delete_edge(self, edge_id_value: str, edited_by: str = "user") -> None:
        self.store.init_db()
        self.store.delete_edge(edge_id_value, edited_by=edited_by)

    def delete_standard(
        self,
        standard_id: str,
        *,
        delete_generated_entries: bool,
        delete_source_file: bool = False,
    ) -> dict[str, Any]:
        self.store.init_db()
        deleted_vectors = 0
        if delete_generated_entries:
            vector_store = self.vector_store
            if vector_store is None:
                if self.settings is None:
                    raise ValueError("settings are required to open the vector store for standard deletion")
                vector_store = LanceDBVectorStore(self.settings.lancedb_path, self.settings.embedding_dim)
                self.vector_store = vector_store
            deleted_vectors = vector_store.delete_by_standard(standard_id)
        result = self.store.delete_standard(standard_id, delete_generated_entries)
        result["deleted_vectors"] = deleted_vectors
        if delete_source_file and result["source_path"]:
            source_path = Path(result["source_path"])
            if source_path.exists():
                source_path.unlink()
                result["deleted_source_file"] = True
            else:
                result["deleted_source_file"] = False
        return result

    def reindex_dirty(self) -> dict[str, Any]:
        vector_store, embedder = self._query_clients()
        dirty = self.store.dirty_objects()
        records = self.store.embedding_records(dirty_only=True)
        indexed = vector_store.upsert_records(records, embedder)
        node_ids = [item["id"] for item in dirty if item["object_type"] == "node"]
        edge_ids = [item["id"] for item in dirty if item["object_type"] == "edge"]
        self.store.mark_clean("node", node_ids)
        self.store.mark_clean("edge", edge_ids)
        return {"dirty_count": len(dirty), "indexed_count": indexed}

    def reindex_standard(self, standard_id: str) -> dict[str, Any]:
        self.store.init_db()
        vector_store, embedder = self._query_clients()
        deleted = vector_store.delete_by_standard(standard_id)
        records = self.store.embedding_records(standard_id=standard_id)
        indexed = vector_store.upsert_records(records, embedder)
        return {"standard_id": standard_id, "deleted_vectors": deleted, "indexed_count": indexed}


def _display_standard_id(standard_id: str) -> str:
    return f"display::standard::{standard_id}"


def _display_section_id(section_id: str) -> str:
    return f"display::section::{section_id}"


def _section_display_name(section: dict[str, Any]) -> str:
    return " ".join(part for part in [section.get("number", ""), section.get("title", "")] if part).strip() or section["id"]


def _display_edge(source_id: str, target_id: str, edge_type: str, label: str) -> dict[str, Any]:
    return {
        "id": f"display::edge::{source_id}::{target_id}::{edge_type}",
        "source_id": source_id,
        "target_id": target_id,
        "edge_type": edge_type,
        "label": label,
        "description": label,
        "evidence": "",
        "condition_text": "",
        "default_value": "",
        "extra": {},
        "kind": "display",
    }


def _safe_upload_name(filename: str) -> str:
    name = Path(filename).name.strip()
    if not name:
        raise ValueError("uploaded Markdown filename is required")
    return re.sub(r"[^A-Za-z0-9._\-\u4e00-\u9fff]+", "-", name)
