from __future__ import annotations

import json
import re
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

from standardrag.constants import EDGE_TYPES, JOB_PHASES, JOB_STATUSES, SEMANTIC_NODE_TYPES
from standardrag.documents import Chunk, ParsedSection, ParsedStandard
from standardrag.ids import edge_id, edit_id, node_id, short_hash
from standardrag.schemas import EdgeExtraction, NodeExtraction, SameAsCandidate

NODE_COLUMN_DEFINITIONS = {
    "keywords_json": "TEXT DEFAULT '[]'",
    "extra_json": "TEXT DEFAULT '{}'",
}
EDGE_COLUMN_DEFINITIONS = {"extra_json": "TEXT DEFAULT '{}'"}


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


class SQLiteStore:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._lock = threading.RLock()

    @contextmanager
    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_db(self) -> None:
        with self._lock, self.connect() as conn:
            conn.executescript(
                f"""
                CREATE TABLE IF NOT EXISTS standards (
                    id TEXT PRIMARY KEY,
                    title TEXT,
                    source_path TEXT,
                    created_at TEXT,
                    updated_at TEXT
                );

                CREATE TABLE IF NOT EXISTS sections (
                    id TEXT PRIMARY KEY,
                    standard_id TEXT,
                    parent_id TEXT NULL,
                    number TEXT,
                    title TEXT,
                    level INTEGER,
                    order_index INTEGER,
                    text TEXT,
                    created_at TEXT,
                    updated_at TEXT
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    standard_id TEXT,
                    section_id TEXT,
                    order_index INTEGER,
                    text TEXT,
                    text_hash TEXT,
                    token_count INTEGER,
                    created_at TEXT
                );

                CREATE TABLE IF NOT EXISTS section_summaries (
                    section_id TEXT PRIMARY KEY,
                    standard_id TEXT,
                    text TEXT,
                    text_hash TEXT,
                    created_at TEXT,
                    updated_at TEXT
                );

                CREATE TABLE IF NOT EXISTS nodes (
                    id TEXT PRIMARY KEY,
                    standard_id TEXT,
                    section_id TEXT,
                    chunk_id TEXT,
                    type TEXT CHECK (type IN {self._sql_tuple(SEMANTIC_NODE_TYPES)}),
                    name TEXT,
                    artifact_type TEXT NULL,
                    description TEXT,
                    keywords_json TEXT DEFAULT '[]',
                    extra_json TEXT DEFAULT '{{}}',
                    evidence TEXT,
                    source TEXT DEFAULT 'llm',
                    dirty INTEGER DEFAULT 0,
                    created_at TEXT,
                    updated_at TEXT
                );

                CREATE TABLE IF NOT EXISTS edges (
                    id TEXT PRIMARY KEY,
                    standard_id TEXT,
                    section_id TEXT,
                    chunk_id TEXT,
                    source_id TEXT,
                    target_id TEXT,
                    edge_type TEXT CHECK (edge_type IN {self._sql_tuple(EDGE_TYPES)}),
                    label TEXT,
                    description TEXT,
                    evidence TEXT,
                    condition_text TEXT,
                    modality TEXT,
                    default_value TEXT,
                    via_id TEXT NULL,
                    extra_json TEXT DEFAULT '{{}}',
                    source TEXT DEFAULT 'llm',
                    dirty INTEGER DEFAULT 0,
                    created_at TEXT,
                    updated_at TEXT
                );

                CREATE TABLE IF NOT EXISTS extraction_jobs (
                    id TEXT PRIMARY KEY,
                    standard_id TEXT,
                    section_id TEXT,
                    chunk_id TEXT,
                    phase TEXT CHECK (phase IN {self._sql_tuple(JOB_PHASES)}),
                    status TEXT CHECK (status IN {self._sql_tuple(JOB_STATUSES)}),
                    attempts INTEGER,
                    cache_key TEXT,
                    error TEXT,
                    started_at TEXT,
                    finished_at TEXT
                );

                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    prompt_version TEXT,
                    model TEXT,
                    request_json TEXT,
                    response_json TEXT,
                    created_at TEXT
                );

                CREATE TABLE IF NOT EXISTS edit_history (
                    id TEXT PRIMARY KEY,
                    object_type TEXT CHECK (object_type IN ('node', 'edge')),
                    object_id TEXT,
                    before_json TEXT,
                    after_json TEXT,
                    edited_by TEXT,
                    created_at TEXT
                );

                CREATE TABLE IF NOT EXISTS extraction_diagnostics (
                    id TEXT PRIMARY KEY,
                    standard_id TEXT,
                    section_id TEXT,
                    pass TEXT,
                    prompt_version TEXT,
                    severity TEXT,
                    code TEXT,
                    payload_json TEXT,
                    status TEXT,
                    created_at TEXT,
                    resolved_at TEXT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_sections_standard ON sections(standard_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_standard ON chunks(standard_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_section ON chunks(section_id);
                CREATE INDEX IF NOT EXISTS idx_nodes_standard ON nodes(standard_id);
                CREATE INDEX IF NOT EXISTS idx_nodes_section ON nodes(section_id);
                CREATE INDEX IF NOT EXISTS idx_edges_standard ON edges(standard_id);
                CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source_id);
                CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target_id);
                CREATE INDEX IF NOT EXISTS idx_jobs_chunk_phase ON extraction_jobs(chunk_id, phase);
                CREATE INDEX IF NOT EXISTS idx_diagnostics_standard ON extraction_diagnostics(standard_id);
                CREATE INDEX IF NOT EXISTS idx_diagnostics_status ON extraction_diagnostics(status, pass, code);
                """
            )
            self._ensure_columns(conn, "nodes", NODE_COLUMN_DEFINITIONS)
            self._ensure_columns(conn, "edges", EDGE_COLUMN_DEFINITIONS)

    def upsert_standard(self, standard: ParsedStandard) -> None:
        now = utc_now()
        with self._lock, self.connect() as conn:
            conn.execute(
                """
                INSERT INTO standards (id, title, source_path, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title=excluded.title,
                    source_path=excluded.source_path,
                    updated_at=excluded.updated_at
                """,
                (standard.id, standard.title, standard.source_path, now, now),
            )

    def upsert_sections(self, sections: list[ParsedSection]) -> None:
        now = utc_now()
        with self._lock, self.connect() as conn:
            for section in sections:
                conn.execute(
                    """
                    INSERT INTO sections
                    (id, standard_id, parent_id, number, title, level, order_index, text, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        standard_id=excluded.standard_id,
                        parent_id=excluded.parent_id,
                        number=excluded.number,
                        title=excluded.title,
                        level=excluded.level,
                        order_index=excluded.order_index,
                        text=excluded.text,
                        updated_at=excluded.updated_at
                    """,
                    (
                        section.id,
                        section.standard_id,
                        section.parent_id,
                        section.number,
                        section.title,
                        section.level,
                        section.order_index,
                        section.text,
                        now,
                        now,
                    ),
                )

    def upsert_chunks(self, chunks: list[Chunk]) -> None:
        now = utc_now()
        with self._lock, self.connect() as conn:
            for chunk in chunks:
                conn.execute(
                    """
                    INSERT INTO chunks
                    (id, standard_id, section_id, order_index, text, text_hash, token_count, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        standard_id=excluded.standard_id,
                        section_id=excluded.section_id,
                        order_index=excluded.order_index,
                        text=excluded.text,
                        text_hash=excluded.text_hash,
                        token_count=excluded.token_count
                    """,
                    (
                        chunk.id,
                        chunk.standard_id,
                        chunk.section_id,
                        chunk.order_index,
                        chunk.text,
                        chunk.text_hash,
                        chunk.token_count,
                        now,
                    ),
                )

    def ensure_job(self, chunk: Chunk, phase: str, cache_key: str) -> dict[str, Any]:
        job_id = self.job_id(chunk.id, phase)
        now = utc_now()
        with self._lock, self.connect() as conn:
            row = conn.execute("SELECT * FROM extraction_jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO extraction_jobs
                    (id, standard_id, section_id, chunk_id, phase, status, attempts, cache_key, error, started_at, finished_at)
                    VALUES (?, ?, ?, ?, ?, 'pending', 0, ?, NULL, NULL, NULL)
                    """,
                    (job_id, chunk.standard_id, chunk.section_id, chunk.id, phase, cache_key),
                )
            elif row["cache_key"] != cache_key:
                conn.execute(
                    """
                    UPDATE extraction_jobs
                    SET status='pending', attempts=0, cache_key=?, error=NULL, started_at=NULL, finished_at=NULL
                    WHERE id=?
                    """,
                    (cache_key, job_id),
                )
            elif row["status"] == "running":
                conn.execute(
                    "UPDATE extraction_jobs SET status='pending', error=NULL WHERE id=?",
                    (job_id,),
                )
            return self._row_to_dict(conn.execute("SELECT * FROM extraction_jobs WHERE id = ?", (job_id,)).fetchone())

    def get_job(self, chunk_id: str, phase: str) -> dict[str, Any] | None:
        with self._lock, self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM extraction_jobs WHERE id = ?",
                (self.job_id(chunk_id, phase),),
            ).fetchone()
            return self._row_to_dict(row) if row else None

    def job_needs_run(self, chunk_id: str, phase: str) -> bool:
        job = self.get_job(chunk_id, phase)
        if job is None:
            raise ValueError(f"job was not prepared: {chunk_id} {phase}")
        return job["status"] != "done"

    def mark_job_running(self, chunk_id: str, phase: str) -> int:
        now = utc_now()
        job_id = self.job_id(chunk_id, phase)
        with self._lock, self.connect() as conn:
            row = conn.execute("SELECT attempts FROM extraction_jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                raise ValueError(f"job was not prepared: {job_id}")
            attempts = int(row["attempts"]) + 1
            conn.execute(
                """
                UPDATE extraction_jobs
                SET status='running', attempts=?, error=NULL, started_at=?, finished_at=NULL
                WHERE id=?
                """,
                (attempts, now, job_id),
            )
            return attempts

    def mark_job_done(self, chunk_id: str, phase: str) -> None:
        now = utc_now()
        with self._lock, self.connect() as conn:
            conn.execute(
                """
                UPDATE extraction_jobs
                SET status='done', error=NULL, finished_at=?
                WHERE id=?
                """,
                (now, self.job_id(chunk_id, phase)),
            )

    def mark_job_failed(self, chunk_id: str, phase: str, error: str) -> None:
        now = utc_now()
        with self._lock, self.connect() as conn:
            conn.execute(
                """
                UPDATE extraction_jobs
                SET status='failed', error=?, finished_at=?
                WHERE id=?
                """,
                (error, now, self.job_id(chunk_id, phase)),
            )

    def reset_failed_job(self, chunk_id: str, phase: str) -> None:
        with self._lock, self.connect() as conn:
            conn.execute(
                """
                UPDATE extraction_jobs
                SET status='pending', attempts=0, error=NULL, started_at=NULL, finished_at=NULL
                WHERE id=? AND status='failed'
                """,
                (self.job_id(chunk_id, phase),),
            )

    def get_cache(self, cache_key: str) -> dict[str, Any] | None:
        with self._lock, self.connect() as conn:
            row = conn.execute("SELECT response_json FROM llm_cache WHERE cache_key=?", (cache_key,)).fetchone()
            if row is None:
                return None
            return json.loads(row["response_json"])

    def put_cache(
        self,
        cache_key: str,
        prompt_version: str,
        model: str,
        request: dict[str, Any],
        response: dict[str, Any],
    ) -> None:
        now = utc_now()
        with self._lock, self.connect() as conn:
            conn.execute(
                """
                INSERT INTO llm_cache (cache_key, prompt_version, model, request_json, response_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    prompt_version=excluded.prompt_version,
                    model=excluded.model,
                    request_json=excluded.request_json,
                    response_json=excluded.response_json
                """,
                (
                    cache_key,
                    prompt_version,
                    model,
                    json.dumps(request, ensure_ascii=False, sort_keys=True),
                    json.dumps(response, ensure_ascii=False, sort_keys=True),
                    now,
                ),
            )

    def replace_extracted_nodes(self, chunk: Chunk, extraction: NodeExtraction) -> dict[str, str]:
        now = utc_now()
        local_to_global: dict[str, str] = {}
        with self._lock, self.connect() as conn:
            conn.execute("DELETE FROM edges WHERE chunk_id=? AND source IN ('llm', 'deterministic')", (chunk.id,))
            conn.execute("DELETE FROM nodes WHERE chunk_id=? AND source='llm'", (chunk.id,))
            for extracted in extraction.nodes:
                global_id = node_id(chunk.id, extracted.local_id)
                local_to_global[extracted.local_id] = global_id
                conn.execute(
                    """
                    INSERT INTO nodes
                    (id, standard_id, section_id, chunk_id, type, name, artifact_type, description,
                     keywords_json, extra_json, evidence, source, dirty, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'llm', 0, ?, ?)
                    """,
                    (
                        global_id,
                        chunk.standard_id,
                        extracted.section_id,
                        chunk.id,
                        extracted.type,
                        extracted.name,
                        extracted.artifact_type,
                        extracted.description,
                        json.dumps(extracted.keywords, ensure_ascii=False),
                        _json_object_dump(extracted.extra),
                        extracted.evidence,
                        now,
                        now,
                    ),
                )
                contains_id = edge_id(chunk.id, chunk.section_id, global_id, "contains", "contains")
                conn.execute(
                    """
                    INSERT OR REPLACE INTO edges
                    (id, standard_id, section_id, chunk_id, source_id, target_id, edge_type, label,
                     description, evidence, condition_text, modality, default_value, via_id, extra_json, source,
                     dirty, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, 'contains', 'contains', '', ?, '', 'none', '', NULL, '{}',
                            'deterministic', 0, ?, ?)
                    """,
                    (contains_id, chunk.standard_id, chunk.section_id, chunk.id, chunk.section_id, global_id, extracted.evidence, now, now),
                )
        return local_to_global

    def replace_extracted_edges(
        self,
        chunk: Chunk,
        extraction: EdgeExtraction,
        local_to_global: dict[str, str],
    ) -> None:
        now = utc_now()
        with self._lock, self.connect() as conn:
            conn.execute("DELETE FROM edges WHERE chunk_id=? AND source='llm'", (chunk.id,))
            for extracted in extraction.edges:
                source_id = local_to_global.get(extracted.source, extracted.source)
                target_id = local_to_global.get(extracted.target, extracted.target)
                via_id = local_to_global.get(extracted.via, extracted.via) if extracted.via else None
                global_edge_id = edge_id(chunk.id, source_id, target_id, extracted.edge_type, extracted.label)
                conn.execute(
                    """
                    INSERT INTO edges
                    (id, standard_id, section_id, chunk_id, source_id, target_id, edge_type, label,
                     description, evidence, condition_text, modality, default_value, via_id, extra_json, source,
                     dirty, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'llm', 0, ?, ?)
                    """,
                    (
                        global_edge_id,
                        chunk.standard_id,
                        chunk.section_id,
                        chunk.id,
                        source_id,
                        target_id,
                        extracted.edge_type,
                        extracted.label,
                        extracted.description,
                        extracted.evidence,
                        extracted.condition_text,
                        extracted.modality,
                        extracted.default_value,
                        via_id,
                        _json_object_dump(extracted.extra),
                        now,
                        now,
                    ),
                )

    def insert_same_as_edges(
        self,
        standard_id: str,
        section_id: str,
        chunk_id: str,
        candidates: Iterable[SameAsCandidate],
    ) -> None:
        now = utc_now()
        with self._lock, self.connect() as conn:
            for candidate in candidates:
                global_edge_id = edge_id(
                    chunk_id,
                    candidate.source_node_id,
                    candidate.target_node_id,
                    "same_as",
                    "same_as",
                )
                conn.execute(
                    """
                    INSERT OR REPLACE INTO edges
                    (id, standard_id, section_id, chunk_id, source_id, target_id, edge_type, label,
                     description, evidence, condition_text, modality, default_value, via_id, extra_json, source,
                     dirty, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, 'same_as', 'same_as', ?, ?, '', 'none', '', NULL, '{}',
                            'llm', 0, ?, ?)
                    """,
                    (
                        global_edge_id,
                        standard_id,
                        section_id,
                        chunk_id,
                        candidate.source_node_id,
                        candidate.target_node_id,
                        candidate.description,
                        candidate.evidence,
                        now,
                        now,
                    ),
                )

    def replace_global_edges(self, standard_id: str, edges: Iterable[dict[str, Any]], source_pass: str = "procedure_stitching") -> None:
        now = utc_now()
        with self._lock, self.connect() as conn:
            conn.execute(
                "DELETE FROM edges WHERE standard_id=? AND json_extract(extra_json, '$.source_pass')=?",
                (standard_id, source_pass),
            )
            for edge in edges:
                row = {
                    "id": edge["id"],
                    "standard_id": standard_id,
                    "section_id": edge["section_id"],
                    "chunk_id": edge.get("chunk_id"),
                    "source_id": edge["source_id"],
                    "target_id": edge["target_id"],
                    "edge_type": edge["edge_type"],
                    "label": edge.get("label", ""),
                    "description": edge.get("description", ""),
                    "evidence": edge.get("evidence", ""),
                    "condition_text": edge.get("condition_text", ""),
                    "modality": edge.get("modality", "none"),
                    "default_value": edge.get("default_value", ""),
                    "via_id": edge.get("via_id"),
                    "extra_json": _json_object_dump(edge.get("extra", {})),
                    "source": "llm",
                    "dirty": 0,
                    "created_at": now,
                    "updated_at": now,
                }
                conn.execute(
                    """
                    INSERT INTO edges
                    (id, standard_id, section_id, chunk_id, source_id, target_id, edge_type, label,
                     description, evidence, condition_text, modality, default_value, via_id, extra_json, source,
                     dirty, created_at, updated_at)
                    VALUES (:id, :standard_id, :section_id, :chunk_id, :source_id, :target_id, :edge_type,
                            :label, :description, :evidence, :condition_text, :modality, :default_value,
                            :via_id, :extra_json, :source, :dirty, :created_at, :updated_at)
                    """,
                    row,
                )

    def insert_global_edges(self, standard_id: str, edges: Iterable[dict[str, Any]]) -> None:
        now = utc_now()
        with self._lock, self.connect() as conn:
            for edge in edges:
                row = {
                    "id": edge["id"],
                    "standard_id": standard_id,
                    "section_id": edge["section_id"],
                    "chunk_id": edge.get("chunk_id"),
                    "source_id": edge["source_id"],
                    "target_id": edge["target_id"],
                    "edge_type": edge["edge_type"],
                    "label": edge.get("label", ""),
                    "description": edge.get("description", ""),
                    "evidence": edge.get("evidence", ""),
                    "condition_text": edge.get("condition_text", ""),
                    "modality": edge.get("modality", "none"),
                    "default_value": edge.get("default_value", ""),
                    "via_id": edge.get("via_id"),
                    "extra_json": _json_object_dump(edge.get("extra", {})),
                    "source": edge.get("source", "llm"),
                    "dirty": int(edge.get("dirty", 0)),
                    "created_at": now,
                    "updated_at": now,
                }
                conn.execute(
                    """
                    INSERT OR REPLACE INTO edges
                    (id, standard_id, section_id, chunk_id, source_id, target_id, edge_type, label,
                     description, evidence, condition_text, modality, default_value, via_id, extra_json, source,
                     dirty, created_at, updated_at)
                    VALUES (:id, :standard_id, :section_id, :chunk_id, :source_id, :target_id, :edge_type,
                            :label, :description, :evidence, :condition_text, :modality, :default_value,
                            :via_id, :extra_json, :source, :dirty, :created_at, :updated_at)
                    """,
                    row,
                )

    def replace_extraction_diagnostics(
        self,
        standard_id: str,
        pass_name: str,
        prompt_version: str,
        diagnostics: Iterable[dict[str, Any]],
    ) -> None:
        now = utc_now()
        with self._lock, self.connect() as conn:
            conn.execute(
                "UPDATE extraction_diagnostics SET status='superseded', resolved_at=? WHERE standard_id=? AND pass=? AND status='open'",
                (now, standard_id, pass_name),
            )
            for diagnostic in diagnostics:
                payload = dict(diagnostic)
                section_id = str(diagnostic.get("section_id") or diagnostic.get("evidence", {}).get("section_id") or "")
                code = str(diagnostic["code"])
                payload_json = json.dumps(payload, ensure_ascii=False, sort_keys=True)
                diagnostic_id = f"diag::{pass_name}::{short_hash('|'.join([standard_id, section_id, code, payload_json]), 20)}"
                conn.execute(
                    """
                    INSERT INTO extraction_diagnostics
                    (id, standard_id, section_id, pass, prompt_version, severity, code, payload_json, status, created_at, resolved_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'open', ?, NULL)
                    ON CONFLICT(id) DO UPDATE SET
                        prompt_version=excluded.prompt_version,
                        severity=excluded.severity,
                        payload_json=excluded.payload_json,
                        status='open',
                        resolved_at=NULL
                    """,
                    (
                        diagnostic_id,
                        standard_id,
                        section_id,
                        pass_name,
                        prompt_version,
                        diagnostic.get("severity", "warning"),
                        code,
                        payload_json,
                        now,
                    ),
                )

    def list_extraction_diagnostics(
        self,
        standard_id: str | None = None,
        status: str | None = None,
        pass_name: str | None = None,
        code: str | None = None,
    ) -> list[dict[str, Any]]:
        sql, params = self._filtered_sql(
            "SELECT * FROM extraction_diagnostics",
            {
                "standard_id": standard_id,
                "status": status,
                "pass": pass_name,
                "code": code,
            },
            query=None,
            query_columns=("payload_json",),
        )
        sql += " ORDER BY created_at, id"
        with self._lock, self.connect() as conn:
            return [_decode_diagnostic(dict(row)) for row in conn.execute(sql, params).fetchall()]

    def list_standards(self) -> list[dict[str, Any]]:
        with self._lock, self.connect() as conn:
            rows = conn.execute("SELECT * FROM standards ORDER BY created_at, id").fetchall()
            return [self._row_to_dict(row) for row in rows]

    def ingest_status(self) -> list[dict[str, Any]]:
        with self._lock, self.connect() as conn:
            standards = [self._row_to_dict(row) for row in conn.execute("SELECT * FROM standards ORDER BY created_at, id").fetchall()]
            for standard in standards:
                standard_id = standard["id"]
                standard["section_count"] = self._count(conn, "sections", standard_id)
                standard["chunk_count"] = self._count(conn, "chunks", standard_id)
                standard["node_count"] = self._count(conn, "nodes", standard_id)
                standard["edge_count"] = self._count(conn, "edges", standard_id)
                job_rows = conn.execute(
                    "SELECT status, COUNT(*) AS count FROM extraction_jobs WHERE standard_id=? GROUP BY status",
                    (standard_id,),
                ).fetchall()
                standard["job_counts"] = {row["status"]: row["count"] for row in job_rows}
            return standards

    def delete_standard(self, standard_id: str, delete_generated_entries: bool) -> dict[str, Any]:
        with self._lock, self.connect() as conn:
            source_row = conn.execute("SELECT source_path FROM standards WHERE id=?", (standard_id,)).fetchone()
            source_path = source_row["source_path"] if source_row else ""
            counts = {
                "standards": self._count(conn, "standards", standard_id, column="id"),
                "sections": self._count(conn, "sections", standard_id),
                "chunks": self._count(conn, "chunks", standard_id),
                "section_summaries": self._count(conn, "section_summaries", standard_id),
                "nodes": self._count(conn, "nodes", standard_id),
                "edges": self._count(conn, "edges", standard_id),
                "jobs": self._count(conn, "extraction_jobs", standard_id),
                "diagnostics": self._count(conn, "extraction_diagnostics", standard_id),
                "llm_cache": 0,
                "edit_history": 0,
            }
            if not delete_generated_entries:
                conn.execute("DELETE FROM standards WHERE id=?", (standard_id,))
                return {
                    "standard_id": standard_id,
                    "source_path": source_path,
                    "deleted_generated_entries": False,
                    "deleted": {"standards": counts["standards"]},
                }

            node_ids = [row["id"] for row in conn.execute("SELECT id FROM nodes WHERE standard_id=?", (standard_id,)).fetchall()]
            edge_ids = [row["id"] for row in conn.execute("SELECT id FROM edges WHERE standard_id=?", (standard_id,)).fetchall()]
            cache_keys = [
                row["cache_key"]
                for row in conn.execute(
                    "SELECT DISTINCT cache_key FROM extraction_jobs WHERE standard_id=? AND cache_key IS NOT NULL",
                    (standard_id,),
                ).fetchall()
            ]
            counts["llm_cache"] = self._count_in(conn, "llm_cache", "cache_key", cache_keys)
            counts["edit_history"] = self._count_edit_history(conn, node_ids, edge_ids)
            self._delete_edit_history(conn, node_ids, edge_ids)
            self._delete_in(conn, "llm_cache", "cache_key", cache_keys)
            conn.execute("DELETE FROM extraction_jobs WHERE standard_id=?", (standard_id,))
            conn.execute("DELETE FROM extraction_diagnostics WHERE standard_id=?", (standard_id,))
            conn.execute("DELETE FROM edges WHERE standard_id=?", (standard_id,))
            conn.execute("DELETE FROM nodes WHERE standard_id=?", (standard_id,))
            conn.execute("DELETE FROM chunks WHERE standard_id=?", (standard_id,))
            conn.execute("DELETE FROM section_summaries WHERE standard_id=?", (standard_id,))
            conn.execute("DELETE FROM sections WHERE standard_id=?", (standard_id,))
            conn.execute("DELETE FROM standards WHERE id=?", (standard_id,))
            return {
                "standard_id": standard_id,
                "source_path": source_path,
                "deleted_generated_entries": True,
                "deleted": counts,
            }

    def list_sections(self, standard_id: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM sections"
        params: list[Any] = []
        if standard_id:
            sql += " WHERE standard_id=?"
            params.append(standard_id)
        sql += " ORDER BY order_index"
        with self._lock, self.connect() as conn:
            return [self._row_to_dict(row) for row in conn.execute(sql, params).fetchall()]

    def delete_chunk_ids(self, chunk_ids: list[str]) -> int:
        if not chunk_ids:
            return 0
        placeholders = ", ".join("?" for _ in chunk_ids)
        with self._lock, self.connect() as conn:
            conn.execute(f"DELETE FROM edges WHERE chunk_id IN ({placeholders})", chunk_ids)
            conn.execute(f"DELETE FROM nodes WHERE chunk_id IN ({placeholders})", chunk_ids)
            conn.execute(f"DELETE FROM extraction_jobs WHERE chunk_id IN ({placeholders})", chunk_ids)
            cur = conn.execute(f"DELETE FROM chunks WHERE id IN ({placeholders})", chunk_ids)
            return int(cur.rowcount or 0)

    def delete_section_ids(self, section_ids: list[str]) -> int:
        if not section_ids:
            return 0
        placeholders = ", ".join("?" for _ in section_ids)
        with self._lock, self.connect() as conn:
            # Best-effort cleanup for any generated entries that might key by section.
            conn.execute(f"DELETE FROM edges WHERE section_id IN ({placeholders})", section_ids)
            conn.execute(f"DELETE FROM nodes WHERE section_id IN ({placeholders})", section_ids)
            conn.execute(f"DELETE FROM chunks WHERE section_id IN ({placeholders})", section_ids)
            conn.execute(f"DELETE FROM section_summaries WHERE section_id IN ({placeholders})", section_ids)
            conn.execute(f"DELETE FROM extraction_jobs WHERE section_id IN ({placeholders})", section_ids)
            conn.execute(f"DELETE FROM extraction_diagnostics WHERE section_id IN ({placeholders})", section_ids)
            cur = conn.execute(f"DELETE FROM sections WHERE id IN ({placeholders})", section_ids)
            return int(cur.rowcount or 0)

    def list_chunks(self, standard_id: str | None = None, section_id: str | None = None) -> list[dict[str, Any]]:
        filters: list[str] = []
        params: list[Any] = []
        if standard_id:
            filters.append("standard_id=?")
            params.append(standard_id)
        if section_id:
            filters.append("section_id=?")
            params.append(section_id)
        sql = "SELECT * FROM chunks"
        if filters:
            sql += " WHERE " + " AND ".join(filters)
        sql += " ORDER BY order_index"
        with self._lock, self.connect() as conn:
            return [self._row_to_dict(row) for row in conn.execute(sql, params).fetchall()]

    def list_section_summaries(self, standard_id: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT * FROM section_summaries"
        params: list[Any] = []
        if standard_id:
            sql += " WHERE standard_id=?"
            params.append(standard_id)
        sql += " ORDER BY section_id"
        with self._lock, self.connect() as conn:
            return [self._row_to_dict(row) for row in conn.execute(sql, params).fetchall()]

    def upsert_section_summaries(self, summaries: list[dict[str, Any]]) -> int:
        if not summaries:
            return 0
        now = utc_now()
        with self._lock, self.connect() as conn:
            for s in summaries:
                conn.execute(
                    """
                    INSERT INTO section_summaries(section_id, standard_id, text, text_hash, created_at, updated_at)
                    VALUES(?,?,?,?,?,?)
                    ON CONFLICT(section_id) DO UPDATE SET
                        standard_id=excluded.standard_id,
                        text=excluded.text,
                        text_hash=excluded.text_hash,
                        updated_at=excluded.updated_at
                    """,
                    (
                        s["section_id"],
                        s["standard_id"],
                        s.get("text") or "",
                        s.get("text_hash") or "",
                        s.get("created_at") or now,
                        now,
                    ),
                )
            return len(summaries)

    def delete_section_summary_ids(self, section_ids: list[str]) -> int:
        if not section_ids:
            return 0
        placeholders = ", ".join("?" for _ in section_ids)
        with self._lock, self.connect() as conn:
            cur = conn.execute(f"DELETE FROM section_summaries WHERE section_id IN ({placeholders})", section_ids)
            return int(cur.rowcount or 0)

    def list_nodes(
        self,
        standard_id: str | None = None,
        section_id: str | None = None,
        node_type: str | None = None,
        query: str | None = None,
    ) -> list[dict[str, Any]]:
        sql, params = self._filtered_sql(
            "SELECT * FROM nodes",
            {
                "standard_id": standard_id,
                "section_id": section_id,
                "type": node_type,
            },
            query=query,
            query_columns=("name", "description", "keywords_json", "extra_json", "evidence"),
        )
        sql += " ORDER BY section_id, name"
        with self._lock, self.connect() as conn:
            return [self._row_to_dict(row) for row in conn.execute(sql, params).fetchall()]

    def list_edges(
        self,
        standard_id: str | None = None,
        section_id: str | None = None,
        edge_type: str | None = None,
        query: str | None = None,
    ) -> list[dict[str, Any]]:
        sql, params = self._filtered_sql(
            "SELECT * FROM edges",
            {
                "standard_id": standard_id,
                "section_id": section_id,
                "edge_type": edge_type,
            },
            query=query,
            query_columns=("label", "description", "evidence", "condition_text", "default_value", "extra_json"),
        )
        sql += " ORDER BY section_id, edge_type, id"
        with self._lock, self.connect() as conn:
            return [self._row_to_dict(row) for row in conn.execute(sql, params).fetchall()]

    def get_node(self, node_id_value: str) -> dict[str, Any] | None:
        return self._get_by_id("nodes", node_id_value)

    def get_edge(self, edge_id_value: str) -> dict[str, Any] | None:
        return self._get_by_id("edges", edge_id_value)

    def get_section(self, section_id_value: str) -> dict[str, Any] | None:
        return self._get_by_id("sections", section_id_value)

    def get_chunk(self, chunk_id_value: str) -> dict[str, Any] | None:
        return self._get_by_id("chunks", chunk_id_value)

    def adjacent_edges(self, node_ids: Iterable[str]) -> list[dict[str, Any]]:
        ids = list(dict.fromkeys(node_ids))
        if not ids:
            return []
        placeholders = ", ".join("?" for _ in ids)
        sql = f"SELECT * FROM edges WHERE source_id IN ({placeholders}) OR target_id IN ({placeholders})"
        with self._lock, self.connect() as conn:
            return [self._row_to_dict(row) for row in conn.execute(sql, [*ids, *ids]).fetchall()]

    def nodes_by_ids(self, node_ids: Iterable[str]) -> list[dict[str, Any]]:
        ids = list(dict.fromkeys(node_ids))
        if not ids:
            return []
        placeholders = ", ".join("?" for _ in ids)
        with self._lock, self.connect() as conn:
            rows = conn.execute(f"SELECT * FROM nodes WHERE id IN ({placeholders})", ids).fetchall()
            return [self._row_to_dict(row) for row in rows]

    def chunks_by_ids(self, chunk_ids: Iterable[str]) -> list[dict[str, Any]]:
        ids = list(dict.fromkeys(chunk_ids))
        if not ids:
            return []
        placeholders = ", ".join("?" for _ in ids)
        with self._lock, self.connect() as conn:
            rows = conn.execute(f"SELECT * FROM chunks WHERE id IN ({placeholders})", ids).fetchall()
            return [self._row_to_dict(row) for row in rows]

    def create_node(self, values: dict[str, Any], edited_by: str = "user") -> dict[str, Any]:
        now = utc_now()
        row = {
            "id": values["id"],
            "standard_id": values["standard_id"],
            "section_id": values["section_id"],
            "chunk_id": values.get("chunk_id"),
            "type": values["type"],
            "name": values["name"],
            "artifact_type": values.get("artifact_type"),
            "description": values.get("description", ""),
            "keywords_json": json.dumps(values.get("keywords", []), ensure_ascii=False),
            "extra_json": _json_object_dump(values.get("extra", {})),
            "evidence": values.get("evidence", ""),
            "source": "manual",
            "dirty": 1,
            "created_at": now,
            "updated_at": now,
        }
        with self._lock, self.connect() as conn:
            conn.execute(
                """
                INSERT INTO nodes
                (id, standard_id, section_id, chunk_id, type, name, artifact_type, description,
                 keywords_json, extra_json, evidence, source, dirty, created_at, updated_at)
                VALUES (:id, :standard_id, :section_id, :chunk_id, :type, :name, :artifact_type,
                        :description, :keywords_json, :extra_json, :evidence, :source, :dirty, :created_at, :updated_at)
                """,
                row,
            )
            self._record_edit(conn, "node", row["id"], None, row, edited_by, now)
        return _decode_record(row)

    def update_node(self, node_id_value: str, updates: dict[str, Any], edited_by: str = "user") -> dict[str, Any]:
        allowed = {"type", "name", "artifact_type", "description", "keywords", "extra", "evidence", "section_id", "chunk_id"}
        return self._update_object("nodes", "node", node_id_value, updates, allowed, edited_by)

    def delete_node(self, node_id_value: str, edited_by: str = "user") -> None:
        self._delete_object("nodes", "node", node_id_value, edited_by)

    def create_edge(self, values: dict[str, Any], edited_by: str = "user") -> dict[str, Any]:
        now = utc_now()
        row = {
            "id": values["id"],
            "standard_id": values["standard_id"],
            "section_id": values["section_id"],
            "chunk_id": values.get("chunk_id"),
            "source_id": values["source_id"],
            "target_id": values["target_id"],
            "edge_type": values["edge_type"],
            "label": values.get("label", ""),
            "description": values.get("description", ""),
            "evidence": values.get("evidence", ""),
            "condition_text": values.get("condition_text", ""),
            "modality": values.get("modality", "none"),
            "default_value": values.get("default_value", ""),
            "via_id": values.get("via_id"),
            "extra_json": _json_object_dump(values.get("extra", {})),
            "source": "manual",
            "dirty": 1,
            "created_at": now,
            "updated_at": now,
        }
        with self._lock, self.connect() as conn:
            conn.execute(
                """
                INSERT INTO edges
                (id, standard_id, section_id, chunk_id, source_id, target_id, edge_type, label,
                 description, evidence, condition_text, modality, default_value, via_id, extra_json, source,
                 dirty, created_at, updated_at)
                VALUES (:id, :standard_id, :section_id, :chunk_id, :source_id, :target_id, :edge_type,
                        :label, :description, :evidence, :condition_text, :modality, :default_value,
                        :via_id, :extra_json, :source, :dirty, :created_at, :updated_at)
                """,
                row,
            )
            self._record_edit(conn, "edge", row["id"], None, row, edited_by, now)
        return _decode_record(row)

    def update_edge(self, edge_id_value: str, updates: dict[str, Any], edited_by: str = "user") -> dict[str, Any]:
        allowed = {
            "section_id",
            "chunk_id",
            "source_id",
            "target_id",
            "edge_type",
            "label",
            "description",
            "evidence",
            "condition_text",
            "modality",
            "default_value",
            "via_id",
            "extra",
        }
        return self._update_object("edges", "edge", edge_id_value, updates, allowed, edited_by)

    def delete_edge(self, edge_id_value: str, edited_by: str = "user") -> None:
        self._delete_object("edges", "edge", edge_id_value, edited_by)

    def dirty_objects(self) -> list[dict[str, Any]]:
        with self._lock, self.connect() as conn:
            rows: list[dict[str, Any]] = []
            rows.extend(
                {"object_type": "node", **self._row_to_dict(row)}
                for row in conn.execute("SELECT * FROM nodes WHERE dirty=1").fetchall()
            )
            rows.extend(
                {"object_type": "edge", **self._row_to_dict(row)}
                for row in conn.execute("SELECT * FROM edges WHERE dirty=1").fetchall()
            )
            return rows

    def mark_clean(self, object_type: str, object_ids: Iterable[str]) -> None:
        ids = list(object_ids)
        if not ids:
            return
        table = "nodes" if object_type == "node" else "edges"
        placeholders = ", ".join("?" for _ in ids)
        with self._lock, self.connect() as conn:
            conn.execute(f"UPDATE {table} SET dirty=0 WHERE id IN ({placeholders})", ids)

    def get_evidence(self, evidence_id: str) -> dict[str, Any] | None:
        for table, object_type, text_column in (
            ("sections", "section", "text"),
            ("chunks", "chunk", "text"),
            ("nodes", "node", "evidence"),
            ("edges", "edge", "evidence"),
        ):
            row = self._get_by_id(table, evidence_id)
            if row is not None:
                return {"id": evidence_id, "object_type": object_type, "text": row[text_column], "record": row}
        return None

    def embedding_records(
        self,
        standard_id: str | None = None,
        chunk_id: str | None = None,
        dirty_only: bool = False,
    ) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        with self._lock, self.connect() as conn:
            if not dirty_only:
                chunk_filter, chunk_params = self._chunk_filter(standard_id, chunk_id)
                for row in conn.execute(f"SELECT * FROM chunks{chunk_filter}", chunk_params).fetchall():
                    data = self._row_to_dict(row)
                    records.append(
                        {
                            "id": f"vector::chunk::{data['id']}",
                            "object_type": "chunk",
                            "object_id": data["id"],
                            "standard_id": data["standard_id"],
                            "section_id": data["section_id"],
                            "text": data["text"],
                            "metadata": data,
                        }
                    )
            supported_concept_ids = self._procedure_supported_concept_ids(conn, standard_id, chunk_id)
            condition_supported_node_ids = self._condition_supported_node_ids(conn, standard_id, chunk_id)
            claimed_view_queries = self._claimed_view_query_records(conn, standard_id, chunk_id, supported_concept_ids, condition_supported_node_ids)
            node_filter, node_params = self._semantic_filter("nodes", standard_id, chunk_id, dirty_only)
            for row in conn.execute(f"SELECT * FROM nodes{node_filter}", node_params).fetchall():
                data = self._row_to_dict(row)
                keywords = ", ".join(data["keywords"])
                extra_text = _json_search_text(data["extra"])
                records.append(
                    {
                        "id": f"vector::node::{data['id']}",
                        "object_type": "node",
                        "object_id": data["id"],
                        "standard_id": data["standard_id"],
                        "section_id": data["section_id"],
                        "text": "\n".join(part for part in [data["name"], keywords, data["description"], extra_text, data["evidence"]] if part),
                        "metadata": data,
                    }
                )
                records.extend(claimed_view_queries.get(data["id"], []))
            edge_filter, edge_params = self._semantic_filter("edges", standard_id, chunk_id, dirty_only)
            for row in conn.execute(f"SELECT * FROM edges{edge_filter}", edge_params).fetchall():
                data = self._row_to_dict(row)
                if not _is_condition_vector_edge(data):
                    continue
                extra_text = _json_search_text(data["extra"])
                records.append(
                    {
                        "id": f"vector::edge::{data['id']}",
                        "object_type": "edge",
                        "object_id": data["id"],
                        "standard_id": data["standard_id"],
                        "section_id": data["section_id"],
                        "text": "\n".join(
                            part
                            for part in [
                                data["edge_type"],
                                data["label"],
                                data["description"],
                                data["condition_text"],
                                data["default_value"],
                                extra_text,
                                data["evidence"],
                            ]
                            if part
                        ),
                        "metadata": data,
                    }
                )
        return records

    def _claimed_view_query_records(
        self,
        conn: sqlite3.Connection,
        standard_id: str | None,
        chunk_id: str | None,
        supported_concept_ids: set[str],
        condition_supported_node_ids: set[str],
    ) -> dict[str, list[dict[str, Any]]]:
        filters: list[str] = []
        params: list[Any] = []
        if standard_id:
            filters.append("nodes.standard_id=?")
            params.append(standard_id)
        elif chunk_id:
            chunk_row = conn.execute("SELECT standard_id FROM chunks WHERE id=?", (chunk_id,)).fetchone()
            if chunk_row is not None:
                filters.append("nodes.standard_id=?")
                params.append(chunk_row["standard_id"])
        where = f" WHERE {' AND '.join(filters)}" if filters else ""
        rows = conn.execute(
            f"""
            SELECT nodes.*
            FROM nodes
            LEFT JOIN chunks ON chunks.id = nodes.chunk_id
            LEFT JOIN sections ON sections.id = nodes.section_id
            {where}
            ORDER BY nodes.standard_id,
                     COALESCE(chunks.order_index, sections.order_index, 0),
                     COALESCE(sections.order_index, 0),
                     nodes.created_at,
                     nodes.id
            """,
            params,
        ).fetchall()
        section_cache: dict[str, dict[str, Any]] = {}
        claimed_by_node: dict[str, list[dict[str, Any]]] = {}
        seen_by_standard: dict[str, set[str]] = {}
        for row in rows:
            data = self._row_to_dict(row)
            candidates: list[dict[str, Any]] = []
            if data["type"] == "concept":
                section = section_cache.get(data["section_id"])
                if section is None:
                    section_row = conn.execute("SELECT * FROM sections WHERE id=?", (data["section_id"],)).fetchone()
                    section = self._row_to_dict(section_row) if section_row else {}
                    section_cache[data["section_id"]] = section
                candidates.extend(_concept_view_query_records(data, section, data["id"] in supported_concept_ids, data["id"] in condition_supported_node_ids))
            if data["type"] == "operation":
                candidates.extend(_operation_view_query_records(data, data["id"] in condition_supported_node_ids))
            seen = seen_by_standard.setdefault(data["standard_id"], set())
            for record in candidates:
                key = _view_query_key(record["text"])
                if key in seen:
                    continue
                seen.add(key)
                claimed_by_node.setdefault(data["id"], []).append(record)
        return claimed_by_node

    def _procedure_supported_concept_ids(self, conn: sqlite3.Connection, standard_id: str | None, chunk_id: str | None) -> set[str]:
        params: list[Any] = []
        filters = ["concept.type='concept'", "operation.type='operation'", "edges.edge_type!='same_as'"]
        if standard_id:
            filters.append("concept.standard_id=?")
            params.append(standard_id)
        elif chunk_id:
            chunk_row = conn.execute("SELECT standard_id FROM chunks WHERE id=?", (chunk_id,)).fetchone()
            if chunk_row is not None:
                filters.append("concept.standard_id=?")
                params.append(chunk_row["standard_id"])
        sql = f"""
            SELECT DISTINCT concept.id AS id
            FROM nodes AS concept
            JOIN edges ON edges.source_id = concept.id OR edges.target_id = concept.id
            JOIN nodes AS operation ON operation.id != concept.id AND (operation.id = edges.source_id OR operation.id = edges.target_id)
            WHERE {' AND '.join(filters)}
        """
        return {str(row["id"]) for row in conn.execute(sql, params).fetchall()}

    def _condition_supported_node_ids(self, conn: sqlite3.Connection, standard_id: str | None, chunk_id: str | None) -> set[str]:
        condition_types = tuple(sorted(CONDITION_VECTOR_EDGE_TYPES))
        type_placeholders = ", ".join("?" for _ in condition_types)
        params: list[Any] = [*condition_types]
        filters = [f"(edges.edge_type IN ({type_placeholders}) OR COALESCE(edges.condition_text, '') != '')"]
        if standard_id:
            filters.append("edges.standard_id=?")
            params.append(standard_id)
        elif chunk_id:
            chunk_row = conn.execute("SELECT standard_id FROM chunks WHERE id=?", (chunk_id,)).fetchone()
            if chunk_row is not None:
                filters.append("edges.standard_id=?")
                params.append(chunk_row["standard_id"])
        sql = f"""
            SELECT source_id AS id FROM edges WHERE {' AND '.join(filters)}
            UNION
            SELECT target_id AS id FROM edges WHERE {' AND '.join(filters)}
        """
        return {str(row["id"]) for row in conn.execute(sql, [*params, *params]).fetchall() if str(row["id"]).startswith("node::")}

    @staticmethod
    def job_id(chunk_id_value: str, phase: str) -> str:
        return f"job::{chunk_id_value}::{phase}"

    @staticmethod
    def _sql_tuple(values: tuple[str, ...]) -> str:
        return "(" + ", ".join(f"'{value}'" for value in values) + ")"

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return _decode_record(dict(row))

    @staticmethod
    def _ensure_columns(conn: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
        existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        for column, definition in columns.items():
            if column not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def _count(self, conn: sqlite3.Connection, table: str, standard_id: str, column: str = "standard_id") -> int:
        row = conn.execute(f"SELECT COUNT(*) AS count FROM {table} WHERE {column}=?", (standard_id,)).fetchone()
        return int(row["count"])

    def _count_in(self, conn: sqlite3.Connection, table: str, column: str, values: list[str]) -> int:
        if not values:
            return 0
        placeholders = ", ".join("?" for _ in values)
        row = conn.execute(f"SELECT COUNT(*) AS count FROM {table} WHERE {column} IN ({placeholders})", values).fetchone()
        return int(row["count"])

    def _delete_in(self, conn: sqlite3.Connection, table: str, column: str, values: list[str]) -> None:
        if not values:
            return
        placeholders = ", ".join("?" for _ in values)
        conn.execute(f"DELETE FROM {table} WHERE {column} IN ({placeholders})", values)

    def _count_edit_history(self, conn: sqlite3.Connection, node_ids: list[str], edge_ids: list[str]) -> int:
        filters, params = self._edit_history_filters(node_ids, edge_ids)
        if not filters:
            return 0
        row = conn.execute(f"SELECT COUNT(*) AS count FROM edit_history WHERE {' OR '.join(filters)}", params).fetchone()
        return int(row["count"])

    def _delete_edit_history(self, conn: sqlite3.Connection, node_ids: list[str], edge_ids: list[str]) -> None:
        filters, params = self._edit_history_filters(node_ids, edge_ids)
        if filters:
            conn.execute(f"DELETE FROM edit_history WHERE {' OR '.join(filters)}", params)

    def _edit_history_filters(self, node_ids: list[str], edge_ids: list[str]) -> tuple[list[str], list[str]]:
        filters: list[str] = []
        params: list[str] = []
        if node_ids:
            placeholders = ", ".join("?" for _ in node_ids)
            filters.append(f"(object_type='node' AND object_id IN ({placeholders}))")
            params.extend(node_ids)
        if edge_ids:
            placeholders = ", ".join("?" for _ in edge_ids)
            filters.append(f"(object_type='edge' AND object_id IN ({placeholders}))")
            params.extend(edge_ids)
        return filters, params

    def _get_by_id(self, table: str, object_id: str) -> dict[str, Any] | None:
        with self._lock, self.connect() as conn:
            row = conn.execute(f"SELECT * FROM {table} WHERE id=?", (object_id,)).fetchone()
            return self._row_to_dict(row) if row else None

    def _filtered_sql(
        self,
        base: str,
        exact_filters: dict[str, str | None],
        query: str | None,
        query_columns: tuple[str, ...],
    ) -> tuple[str, list[Any]]:
        filters: list[str] = []
        params: list[Any] = []
        for column, value in exact_filters.items():
            if value:
                filters.append(f"{column}=?")
                params.append(value)
        if query:
            like_parts = [f"{column} LIKE ?" for column in query_columns]
            filters.append("(" + " OR ".join(like_parts) + ")")
            params.extend([f"%{query}%"] * len(query_columns))
        if filters:
            base += " WHERE " + " AND ".join(filters)
        return base, params

    def _standard_filter(self, standard_id: str | None) -> tuple[str, list[Any]]:
        if standard_id:
            return " WHERE standard_id=?", [standard_id]
        return "", []

    def _chunk_filter(self, standard_id: str | None, chunk_id: str | None) -> tuple[str, list[Any]]:
        filters: list[str] = []
        params: list[Any] = []
        if standard_id:
            filters.append("standard_id=?")
            params.append(standard_id)
        if chunk_id:
            filters.append("id=?")
            params.append(chunk_id)
        if filters:
            return " WHERE " + " AND ".join(filters), params
        return "", []

    def _semantic_filter(
        self,
        table: str,
        standard_id: str | None,
        chunk_id: str | None,
        dirty_only: bool,
    ) -> tuple[str, list[Any]]:
        filters: list[str] = []
        params: list[Any] = []
        if standard_id:
            filters.append("standard_id=?")
            params.append(standard_id)
        if chunk_id:
            filters.append("chunk_id=?")
            params.append(chunk_id)
        if dirty_only:
            filters.append("dirty=1")
        if filters:
            return " WHERE " + " AND ".join(filters), params
        return "", []

    def _record_edit(
        self,
        conn: sqlite3.Connection,
        object_type: str,
        object_id: str,
        before: dict[str, Any] | None,
        after: dict[str, Any] | None,
        edited_by: str,
        now: str,
    ) -> None:
        before_json = json.dumps(before, ensure_ascii=False, sort_keys=True) if before is not None else ""
        after_json = json.dumps(after, ensure_ascii=False, sort_keys=True) if after is not None else ""
        conn.execute(
            """
            INSERT INTO edit_history (id, object_type, object_id, before_json, after_json, edited_by, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (edit_id(object_type, object_id, after_json, now), object_type, object_id, before_json, after_json, edited_by, now),
        )

    def _update_object(
        self,
        table: str,
        object_type: str,
        object_id_value: str,
        updates: dict[str, Any],
        allowed: set[str],
        edited_by: str,
    ) -> dict[str, Any]:
        invalid = set(updates) - allowed
        if invalid:
            raise ValueError(f"unsupported {object_type} update fields: {sorted(invalid)}")
        now = utc_now()
        with self._lock, self.connect() as conn:
            before_row = conn.execute(f"SELECT * FROM {table} WHERE id=?", (object_id_value,)).fetchone()
            if before_row is None:
                raise ValueError(f"{object_type} not found: {object_id_value}")
            before = self._row_to_dict(before_row)
            db_updates = dict(updates)
            if "keywords" in db_updates:
                db_updates["keywords_json"] = json.dumps(db_updates.pop("keywords"), ensure_ascii=False)
            if "extra" in db_updates:
                db_updates["extra_json"] = _json_object_dump(db_updates.pop("extra"))
            db_updates["dirty"] = 1
            db_updates["updated_at"] = now
            assignments = ", ".join(f"{column}=?" for column in db_updates)
            conn.execute(
                f"UPDATE {table} SET {assignments} WHERE id=?",
                [*db_updates.values(), object_id_value],
            )
            after = self._row_to_dict(conn.execute(f"SELECT * FROM {table} WHERE id=?", (object_id_value,)).fetchone())
            self._record_edit(conn, object_type, object_id_value, before, after, edited_by, now)
            return after

    def _delete_object(self, table: str, object_type: str, object_id_value: str, edited_by: str) -> None:
        now = utc_now()
        with self._lock, self.connect() as conn:
            before_row = conn.execute(f"SELECT * FROM {table} WHERE id=?", (object_id_value,)).fetchone()
            if before_row is None:
                raise ValueError(f"{object_type} not found: {object_id_value}")
            before = self._row_to_dict(before_row)
            conn.execute(f"DELETE FROM {table} WHERE id=?", (object_id_value,))
            self._record_edit(conn, object_type, object_id_value, before, None, edited_by, now)


def _json_object_dump(value: dict[str, Any]) -> str:
    if not isinstance(value, dict):
        raise ValueError("extra must be a JSON object")
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _decode_record(data: dict[str, Any]) -> dict[str, Any]:
    if "keywords_json" in data:
        data["keywords"] = _json_array_load(data["keywords_json"])
    if "extra_json" in data:
        data["extra"] = _json_object_load(data["extra_json"])
    return data


def _json_object_load(value: str | None) -> dict[str, Any]:
    if not value:
        return {}
    loaded = json.loads(value)
    if not isinstance(loaded, dict):
        raise ValueError("stored extra_json is not a JSON object")
    return loaded


def _json_array_load(value: str | None) -> list[str]:
    if not value:
        return []
    loaded = json.loads(value)
    if not isinstance(loaded, list):
        raise ValueError("stored keywords_json is not a JSON array")
    return [str(item) for item in loaded]


def _decode_diagnostic(data: dict[str, Any]) -> dict[str, Any]:
    data["payload"] = _json_object_load(data.get("payload_json"))
    return data


CONDITION_VECTOR_EDGE_TYPES = {"applies_when", "requires", "defaults_to"}
MAX_CONCEPT_VIEW_ALIASES = 3
MAX_OPERATION_VIEW_ALIASES = 5


def _is_condition_vector_edge(edge: dict[str, Any]) -> bool:
    return edge["edge_type"] in CONDITION_VECTOR_EDGE_TYPES or bool(edge.get("condition_text"))


def _concept_view_query_records(concept: dict[str, Any], section: dict[str, Any], include_procedure: bool, include_condition: bool) -> list[dict[str, Any]]:
    aliases = _controlled_concept_aliases(concept, section)
    definition_queries = [
        query
        for alias in aliases
        for query in [
            f"什么是 {alias}",
            f"{alias} 是什么",
            f"{alias} 的定义",
        ]
    ]
    procedure_queries = [
        query
        for alias in aliases
        for query in [
            f"如何进行 {alias}",
            f"{alias} 的步骤",
            f"{alias} 的流程",
            f"{alias} 如何评定",
        ]
    ]
    condition_queries = [
        query
        for alias in aliases
        for query in [
            f"{alias} 什么时候适用",
            f"{alias} 的适用条件",
            f"什么情况下使用 {alias}",
            f"{alias} 怎么选择",
        ]
    ]
    records = [_view_query_record(concept, "concept_definition", query) for query in dict.fromkeys(definition_queries) if query.strip()]
    if include_procedure:
        records.extend(_view_query_record(concept, "procedure", query) for query in dict.fromkeys(procedure_queries) if query.strip())
    if include_condition:
        records.extend(_view_query_record(concept, "condition", query) for query in dict.fromkeys(condition_queries) if query.strip())
    return records


def _operation_view_query_records(operation: dict[str, Any], include_condition: bool) -> list[dict[str, Any]]:
    aliases = _controlled_operation_aliases(operation)
    definition_queries = [
        query
        for alias in aliases
        for query in [
            f"什么是 {alias}",
            f"{alias} 是什么",
            f"{alias} 的定义",
        ]
    ]
    procedure_queries = [
        query
        for alias in aliases
        for query in [
            f"如何进行 {alias}",
            f"{alias} 的步骤",
            f"{alias} 的流程",
            f"{alias} 怎么做",
        ]
    ]
    condition_queries = [
        query
        for alias in aliases
        for query in [
            f"{alias} 什么时候适用",
            f"{alias} 的适用条件",
            f"什么情况下使用 {alias}",
            f"{alias} 怎么选择",
        ]
    ]
    records = [
        *[_view_query_record(operation, "concept_definition", query) for query in dict.fromkeys(definition_queries) if query.strip()],
        *[_view_query_record(operation, "procedure", query) for query in dict.fromkeys(procedure_queries) if query.strip()],
    ]
    if include_condition:
        records.extend(_view_query_record(operation, "condition", query) for query in dict.fromkeys(condition_queries) if query.strip())
    return records


def _controlled_operation_aliases(operation: dict[str, Any]) -> list[str]:
    aliases = [operation["name"]]
    aliases.extend(str(keyword) for keyword in operation.get("keywords", []) if len(_compact_text(str(keyword))) >= 4)
    return list(dict.fromkeys(alias for alias in aliases if alias))[:MAX_OPERATION_VIEW_ALIASES]


def _controlled_concept_aliases(concept: dict[str, Any], section: dict[str, Any]) -> list[str]:
    aliases = [concept["name"]]
    aliases.extend(_section_title_aliases(concept, section))
    aliases.extend(_strong_keyword_aliases(concept))
    return list(dict.fromkeys(alias for alias in aliases if alias))[:MAX_CONCEPT_VIEW_ALIASES]


def _strong_keyword_aliases(concept: dict[str, Any]) -> list[str]:
    compact_name = _compact_text(concept["name"])
    aliases = []
    for keyword in concept.get("keywords", []):
        compact_keyword = _compact_text(keyword)
        if len(compact_keyword) >= 4 and (compact_keyword in compact_name or compact_name in compact_keyword):
            aliases.append(keyword)
    return aliases


def _section_title_aliases(concept: dict[str, Any], section: dict[str, Any]) -> list[str]:
    title = re.sub(r"^\d+(?:\.\d+)*\s*", "", section.get("title", ""))
    match = re.fullmatch(r"(.+?)的(.+)", title)
    if not match:
        return []
    subject, title_method = match.groups()
    aliases = []
    for alias in [concept["name"], *_strong_keyword_aliases(concept)]:
        common_prefix = _common_prefix(_compact_text(alias), _compact_text(title_method))
        class_label = re.sub(r"(评定|评价|计算|方法)$", "", common_prefix)
        if len(class_label) >= 2:
            aliases.append(f"{class_label}{subject}")
    return aliases


def _compact_text(value: str) -> str:
    return re.sub(r"\s+", "", value)


def _view_query_key(value: str) -> str:
    return _compact_text(value)


def _common_prefix(left: str, right: str) -> str:
    index = 0
    for left_char, right_char in zip(left, right, strict=False):
        if left_char != right_char:
            break
        index += 1
    return left[:index]


def _view_query_record(concept: dict[str, Any], view: str, query: str) -> dict[str, Any]:
    record_id = f"view-query::{concept['id']}::{view}::{short_hash(query, 12)}"
    return {
        "id": f"vector::{record_id}",
        "object_type": "view_query",
        "object_id": record_id,
        "standard_id": concept["standard_id"],
        "section_id": concept["section_id"],
        "text": query,
        "metadata": {
            "anchor_node_id": concept["id"],
            "anchor_node_type": concept["type"],
            "anchor_node_name": concept["name"],
            "view": view,
        },
    }


def _json_search_text(value: Any) -> str:
    if value in ({}, [], "", None):
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return "\n".join(part for item in value.items() if (part := _json_search_text(list(item))))
    if isinstance(value, list):
        return "\n".join(part for item in value if (part := _json_search_text(item)))
    return str(value)
