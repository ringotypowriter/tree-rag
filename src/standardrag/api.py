from __future__ import annotations

import logging
from pathlib import Path
import time
from typing import Any, Literal

from fastapi import FastAPI, File, HTTPException, Query as ApiQuery, UploadFile
from pydantic import BaseModel, Field

from standardrag.service import StandardRAG
from standardrag.tree_query import TreeQueryService

logger = logging.getLogger("uvicorn.error")


class IngestRequest(BaseModel):
    path: str | None = None
    markdown: str | None = None
    source_path: str = ""
    global_stitching: bool = True
    replace_existing: bool = False
    extract_workers: int | None = None
    chunk_max_chars: int | None = None


class QueryRequest(BaseModel):
    question: str
    top_k: int = 8
    debug: bool = False
    scope: Literal["local", "full"] = "local"
    hops: int = Field(default=3, ge=0, le=20)
    procedure_scope: Literal["local", "full"] | None = None


class TreeQueryRequest(BaseModel):
    question: str
    standard_id: str | None = None
    top_k: int = Field(default=8, ge=1, le=50)
    expand: bool = True
    neighbor_hops: int = Field(default=2, ge=0, le=5)
    sibling_full_threshold: int = Field(default=7, ge=0, le=200)
    up_hops: int = Field(default=2, ge=0, le=10)
    expansion_token_budget: int = Field(default=1500, ge=0, le=20000)


class NodeWriteRequest(BaseModel):
    id: str | None = None
    standard_id: str
    section_id: str
    chunk_id: str | None = None
    type: str
    name: str
    artifact_type: str | None = None
    description: str = ""
    keywords: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)
    evidence: str = ""
    edited_by: str = "user"


class EdgeWriteRequest(BaseModel):
    id: str | None = None
    standard_id: str
    section_id: str
    chunk_id: str | None = None
    source_id: str
    target_id: str
    edge_type: str
    label: str = ""
    description: str = ""
    evidence: str = ""
    condition_text: str = ""
    modality: str = "none"
    default_value: str = ""
    via_id: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)
    edited_by: str = "user"


class UpdateRequest(BaseModel):
    updates: dict[str, Any]
    edited_by: str = "user"


def create_app(service: StandardRAG | None = None) -> FastAPI:
    app = FastAPI(title="StandardRAG")
    rag = service or StandardRAG.from_env(require_clients=False)

    @app.post("/ingest")
    def ingest(request: IngestRequest):
        started_at = time.monotonic()
        source = request.path or request.source_path or "<inline markdown>"
        logger.info("ingest request started source=%s", source)
        try:
            if request.path:
                result = rag.ingest_file(
                    Path(request.path),
                    global_stitching=request.global_stitching,
                    replace_existing=request.replace_existing,
                    extract_workers=request.extract_workers,
                    chunk_max_chars=request.chunk_max_chars,
                )
            elif request.markdown:
                result = rag.ingest_markdown(
                    request.markdown,
                    source_path=request.source_path,
                    global_stitching=request.global_stitching,
                    replace_existing=request.replace_existing,
                    extract_workers=request.extract_workers,
                    chunk_max_chars=request.chunk_max_chars,
                )
            else:
                raise HTTPException(status_code=400, detail="path or markdown is required")
            logger.info(
                "ingest request completed source=%s standard_id=%s sections=%d chunks=%d failed_jobs=%d duration=%.2fs",
                source,
                result.standard_id,
                result.section_count,
                result.chunk_count,
                len(result.failed_jobs),
                time.monotonic() - started_at,
            )
            return result.__dict__
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("ingest request failed source=%s duration=%.2fs", source, time.monotonic() - started_at)
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/ingest/upload")
    async def ingest_upload(
        file: UploadFile = File(...),
        global_stitching: bool = ApiQuery(True),
        replace_existing: bool = ApiQuery(False),
        extract_workers: int | None = ApiQuery(None),
        chunk_max_chars: int | None = ApiQuery(None),
    ):
        started_at = time.monotonic()
        filename = file.filename or ""
        try:
            content = await file.read()
            logger.info("upload ingest request started filename=%s bytes=%d", filename or "<missing>", len(content))
            result = rag.ingest_uploaded_markdown(
                filename,
                content,
                global_stitching=global_stitching,
                replace_existing=replace_existing,
                extract_workers=extract_workers,
                chunk_max_chars=chunk_max_chars,
            )
            logger.info(
                "upload ingest request completed filename=%s standard_id=%s sections=%d chunks=%d failed_jobs=%d duration=%.2fs",
                filename or "<missing>",
                result.standard_id,
                result.section_count,
                result.chunk_count,
                len(result.failed_jobs),
                time.monotonic() - started_at,
            )
            return result.__dict__
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception(
                "upload ingest request failed filename=%s duration=%.2fs",
                filename or "<missing>",
                time.monotonic() - started_at,
            )
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/ingest/status")
    def ingest_status():
        return rag.ingest_status()

    @app.post("/query")
    def query(request: QueryRequest):
        try:
            explicit_fields = getattr(request, "model_fields_set", set())
            procedure_scope = request.procedure_scope if request.procedure_scope is not None and "scope" not in explicit_fields else None
            return rag.query(
                request.question,
                top_k=request.top_k,
                debug=request.debug,
                scope=request.scope,
                hops=request.hops,
                procedure_scope=procedure_scope,
            ).to_dict(debug=request.debug)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/query-tree")
    def query_tree(request: TreeQueryRequest):
        try:
            rag.ensure_runtime_clients(require_llm=False)
            if rag.vector_store is None or rag.embedder is None:
                raise RuntimeError("embedding clients were not initialized")
            rag.store.init_db()
            result = TreeQueryService(rag.store, rag.vector_store, rag.embedder).query(
                request.question,
                standard_id=request.standard_id,
                top_k=request.top_k,
                expand=request.expand,
                neighbor_hops=request.neighbor_hops,
                sibling_full_threshold=request.sibling_full_threshold,
                up_hops=request.up_hops,
                expansion_token_budget=request.expansion_token_budget,
            )
            return result.to_dict()
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.get("/standards")
    def standards():
        return rag.list_standards()

    @app.delete("/standards/{standard_id}")
    def delete_standard(
        standard_id: str,
        delete_generated_entries: bool = ApiQuery(True),
        delete_source_file: bool = ApiQuery(False),
    ):
        return rag.delete_standard(
            standard_id,
            delete_generated_entries=delete_generated_entries,
            delete_source_file=delete_source_file,
        )

    @app.post("/standards/{standard_id}/reindex")
    def reindex_standard(standard_id: str):
        return rag.reindex_standard(standard_id)

    @app.get("/standards/{standard_id}/sections")
    def sections(standard_id: str):
        return rag.list_sections(standard_id)

    @app.get("/graph")
    def graph(
        standard_id: str | None = None,
        section_id: str | None = None,
        node_type: str | None = None,
        edge_type: str | None = None,
        query: str | None = None,
        graph_mode: str = "semantic",
    ):
        return rag.graph(
            standard_id=standard_id,
            section_id=section_id,
            node_type=node_type,
            edge_type=edge_type,
            query=query,
            graph_mode=graph_mode,
        )

    @app.get("/evidence/{evidence_id}")
    def evidence(evidence_id: str):
        record = rag.evidence(evidence_id)
        if record is None:
            raise HTTPException(status_code=404, detail="evidence not found")
        return record

    @app.post("/nodes")
    def create_node(request: NodeWriteRequest):
        return rag.create_node(request.model_dump(exclude={"edited_by"}), edited_by=request.edited_by)

    @app.put("/nodes/{node_id}")
    def update_node(node_id: str, request: UpdateRequest):
        return rag.update_node(node_id, request.updates, edited_by=request.edited_by)

    @app.delete("/nodes/{node_id}")
    def delete_node(node_id: str, edited_by: str = "user"):
        rag.delete_node(node_id, edited_by=edited_by)
        return {"deleted": node_id}

    @app.post("/edges")
    def create_edge(request: EdgeWriteRequest):
        return rag.create_edge(request.model_dump(exclude={"edited_by"}), edited_by=request.edited_by)

    @app.put("/edges/{edge_id}")
    def update_edge(edge_id: str, request: UpdateRequest):
        return rag.update_edge(edge_id, request.updates, edited_by=request.edited_by)

    @app.delete("/edges/{edge_id}")
    def delete_edge(edge_id: str, edited_by: str = "user"):
        rag.delete_edge(edge_id, edited_by=edited_by)
        return {"deleted": edge_id}

    @app.post("/reindex-dirty")
    def reindex_dirty():
        return rag.reindex_dirty()

    return app


app = create_app()
