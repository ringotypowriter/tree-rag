from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from standardrag.cache import build_cache_key
from standardrag.chunking import create_section_chunks
from standardrag.db import SQLiteStore
from standardrag.documents import Chunk, ParsedStandard
from standardrag.embeddings import EmbeddingClient
from standardrag.llm import LLMClient
from standardrag.parser import parse_markdown_standard
from standardrag.procedure_stitching import ProcedureStitcher
from standardrag.prompts import PromptTemplate, default_prompt_dir, load_prompt
from standardrag.schemas import EdgeExtraction, NodeExtraction, SameAsCandidate, SameAsExtraction
from standardrag.validation import validate_graph
from standardrag.vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestResult:
    standard_id: str
    section_count: int
    chunk_count: int
    failed_jobs: list[dict[str, Any]]
    incomplete_jobs: list[dict[str, Any]]
    validation_errors: list[str]


class Ingestor:
    def __init__(
        self,
        store: SQLiteStore,
        vector_store: VectorStore,
        llm: LLMClient,
        embedder: EmbeddingClient,
        *,
        extract_workers: int = 4,
        retry_max_attempts: int = 3,
        retry_backoff_seconds: float = 0.5,
        prompt_dir: Path | None = None,
        chunk_max_chars: int = 1800,
        global_stitching: bool = True,
    ):
        self.store = store
        self.vector_store = vector_store
        self.llm = llm
        self.embedder = embedder
        self.extract_workers = extract_workers
        self.retry_max_attempts = retry_max_attempts
        self.retry_backoff_seconds = retry_backoff_seconds
        prompt_root = prompt_dir or default_prompt_dir()
        self.node_prompt = load_prompt(prompt_root / "node_extraction.md")
        self.edge_prompt = load_prompt(prompt_root / "edge_extraction.md")
        self.same_as_prompt = load_prompt(prompt_root / "same_as_extraction.md")
        self.procedure_stitching_prompt = load_prompt(prompt_root / "procedure_stitching.md")
        self.chunk_token_size = chunk_max_chars
        self.global_stitching = global_stitching

    def ingest_file(self, path: Path) -> IngestResult:
        logger.info("ingest file read started path=%s", path)
        return self.ingest_markdown(path.read_text(encoding="utf-8"), source_path=str(path))

    def ingest_markdown(self, markdown: str, source_path: str = "") -> IngestResult:
        logger.info("ingest markdown parse started source=%s chars=%d", source_path or "<inline markdown>", len(markdown))
        return self.ingest_standard(parse_markdown_standard(markdown, source_path=source_path), markdown)

    def ingest_standard(self, standard: ParsedStandard, source_markdown: str) -> IngestResult:
        started_at = time.monotonic()
        logger.info(
            "ingest standard started standard_id=%s title=%s sections=%d",
            standard.id,
            standard.title,
            len(standard.sections),
        )
        chunks = create_section_chunks(standard.sections, source_markdown, chunk_token_size=self.chunk_token_size)
        logger.info("ingest chunking completed standard_id=%s chunks=%d", standard.id, len(chunks))
        self.store.init_db()
        self.store.upsert_standard(standard)
        self.store.upsert_sections(standard.sections)
        self.store.upsert_chunks(chunks)
        self._prepare_jobs(chunks)
        logger.info("ingest jobs prepared standard_id=%s chunks=%d", standard.id, len(chunks))

        logger.info("ingest extraction started standard_id=%s chunks=%d workers=%d", standard.id, len(chunks), self.extract_workers)
        with ThreadPoolExecutor(max_workers=self.extract_workers) as executor:
            futures = [executor.submit(self._process_chunk_extraction, chunk) for chunk in chunks]
            for future in as_completed(futures):
                future.result()
        logger.info("ingest extraction completed standard_id=%s", standard.id)

        logger.info("ingest same_as started standard_id=%s chunks=%d workers=%d", standard.id, len(chunks), self.extract_workers)
        with ThreadPoolExecutor(max_workers=self.extract_workers) as executor:
            futures = [executor.submit(self._process_same_as, chunk) for chunk in chunks]
            for future in as_completed(futures):
                future.result()
        logger.info("ingest same_as completed standard_id=%s", standard.id)

        if self.global_stitching:
            logger.info("ingest procedure stitching started standard_id=%s", standard.id)
            ProcedureStitcher(self.store, self.llm, self.procedure_stitching_prompt).stitch(standard.id)
            logger.info("ingest procedure stitching completed standard_id=%s", standard.id)

        logger.info("ingest embedding started standard_id=%s chunks=%d workers=%d", standard.id, len(chunks), self.extract_workers)
        with ThreadPoolExecutor(max_workers=self.extract_workers) as executor:
            futures = [executor.submit(self._process_embedding, chunk) for chunk in chunks]
            for future in as_completed(futures):
                future.result()
        logger.info("ingest embedding completed standard_id=%s", standard.id)

        incomplete_jobs = [
            job
            for chunk in chunks
            for phase in ("nodes", "edges", "same_as", "embedding")
            if (job := self.store.get_job(chunk.id, phase)) and job["status"] != "done"
        ]
        failed_jobs = [job for job in incomplete_jobs if job["status"] == "failed"]
        result = IngestResult(
            standard_id=standard.id,
            section_count=len(standard.sections),
            chunk_count=len(chunks),
            failed_jobs=failed_jobs,
            incomplete_jobs=incomplete_jobs,
            validation_errors=validate_graph(self.store, standard.id),
        )
        logger.info(
            "ingest standard completed standard_id=%s failed_jobs=%d validation_errors=%d duration=%.2fs",
            result.standard_id,
            len(result.failed_jobs),
            len(result.validation_errors),
            time.monotonic() - started_at,
        )
        return result

    def _prepare_jobs(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            for phase, prompt in (
                ("nodes", self.node_prompt),
                ("edges", self.edge_prompt),
                ("same_as", self.same_as_prompt),
            ):
                prompt_version = prompt.version
                if phase == "edges":
                    prompt_version = f"{prompt.version}|nodes={self.node_prompt.version}"
                if phase == "same_as":
                    prompt_version = f"{prompt.version}|nodes={self.node_prompt.version}"
                self.store.ensure_job(
                    chunk,
                    phase,
                    build_cache_key(
                        prompt_version=prompt_version,
                        standard_id=chunk.standard_id,
                        section_id=chunk.section_id,
                        chunk_id=chunk.id,
                        chunk_text_hash=chunk.text_hash,
                        phase=phase,
                        model=self.llm.model,
                    ),
                )
            embedding_key = build_cache_key(
                prompt_version=(
                    "embedding-v1"
                    f"|nodes={self.node_prompt.version}"
                    f"|edges={self.edge_prompt.version}"
                    f"|same_as={self.same_as_prompt.version}"
                ),
                standard_id=chunk.standard_id,
                section_id=chunk.section_id,
                chunk_id=chunk.id,
                chunk_text_hash=chunk.text_hash,
                phase="embedding",
                model=self.embedder.model,
            )
            self.store.ensure_job(chunk, "embedding", embedding_key)

    def _process_chunk_extraction(self, chunk: Chunk) -> None:
        nodes, local_to_global = self._ensure_nodes(chunk)
        if nodes is None:
            return
        self._ensure_edges(chunk, nodes, local_to_global)

    def _ensure_nodes(self, chunk: Chunk) -> tuple[NodeExtraction | None, dict[str, str]]:
        if not self.store.job_needs_run(chunk.id, "nodes"):
            return self._load_node_extraction(chunk)

        completed = self._run_with_retry(chunk, "nodes", lambda: self._extract_nodes(chunk))
        if not completed:
            return None, {}
        return self._load_node_extraction(chunk)

    def _ensure_edges(
        self,
        chunk: Chunk,
        nodes: NodeExtraction,
        local_to_global: dict[str, str],
    ) -> None:
        if not self.store.job_needs_run(chunk.id, "edges"):
            return
        self._run_with_retry(chunk, "edges", lambda: self._extract_edges(chunk, nodes, local_to_global))

    def _extract_nodes(self, chunk: Chunk) -> None:
        job = self.store.get_job(chunk.id, "nodes")
        if job is None:
            raise ValueError(f"nodes job missing for chunk: {chunk.id}")
        cached = self.store.get_cache(job["cache_key"])
        if cached is not None:
            extraction = NodeExtraction.model_validate(cached)
            logger.info("ingest cache hit phase=nodes chunk_id=%s nodes=%d", chunk.id, len(extraction.nodes))
            self.store.replace_extracted_nodes(chunk, extraction)
            return
        prompt = self.node_prompt.render(
            **self._section_prompt_context(chunk),
            chunk_id=chunk.id,
            chunk_text=chunk.text,
        )
        logger.info("ingest llm request phase=nodes chunk_id=%s section_id=%s prompt_version=%s chars=%d", chunk.id, chunk.section_id, self.node_prompt.version, len(prompt))
        started_at = time.monotonic()
        response = self.llm.complete_json(prompt)
        extraction = NodeExtraction.model_validate(response)
        logger.info("ingest llm response phase=nodes chunk_id=%s nodes=%d duration=%.2fs", chunk.id, len(extraction.nodes), time.monotonic() - started_at)
        self._validate_extraction_scope(chunk, extraction.section_id, extraction.chunk_id)
        self.store.put_cache(
            job["cache_key"],
            self.node_prompt.version,
            self.llm.model,
            {"prompt": prompt},
            extraction.model_dump(),
        )
        self.store.replace_extracted_nodes(chunk, extraction)

    def _extract_edges(
        self,
        chunk: Chunk,
        nodes: NodeExtraction,
        local_to_global: dict[str, str],
    ) -> None:
        job = self.store.get_job(chunk.id, "edges")
        if job is None:
            raise ValueError(f"edges job missing for chunk: {chunk.id}")
        cached = self.store.get_cache(job["cache_key"])
        if cached is not None:
            extraction = EdgeExtraction.model_validate(cached)
            logger.info("ingest cache hit phase=edges chunk_id=%s edges=%d", chunk.id, len(extraction.edges))
            extraction.validate_references({node.local_id for node in nodes.nodes})
            self.store.replace_extracted_edges(chunk, extraction, local_to_global)
            return
        node_list = [node.model_dump() for node in nodes.nodes]
        prompt = self.edge_prompt.render(
            **self._section_prompt_context(chunk),
            chunk_id=chunk.id,
            chunk_text=chunk.text,
            nodes_json=json.dumps(node_list, ensure_ascii=False, indent=2),
        )
        logger.info("ingest llm request phase=edges chunk_id=%s section_id=%s prompt_version=%s nodes=%d chars=%d", chunk.id, chunk.section_id, self.edge_prompt.version, len(node_list), len(prompt))
        started_at = time.monotonic()
        response = self.llm.complete_json(prompt)
        extraction = EdgeExtraction.model_validate(response)
        logger.info("ingest llm response phase=edges chunk_id=%s edges=%d duration=%.2fs", chunk.id, len(extraction.edges), time.monotonic() - started_at)
        self._validate_extraction_scope(chunk, extraction.section_id, extraction.chunk_id)
        extraction.validate_references({node.local_id for node in nodes.nodes})
        self.store.put_cache(
            job["cache_key"],
            self.edge_prompt.version,
            self.llm.model,
            {"prompt": prompt, "nodes": node_list},
            extraction.model_dump(),
        )
        self.store.replace_extracted_edges(chunk, extraction, local_to_global)

    def _process_same_as(self, chunk: Chunk) -> None:
        if not self.store.job_needs_run(chunk.id, "same_as"):
            return
        if not self._jobs_done(chunk, ("nodes", "edges")):
            logger.info("ingest same_as waiting for extraction dependencies chunk_id=%s", chunk.id)
            return
        self._run_with_retry(chunk, "same_as", lambda: self._extract_same_as(chunk))

    def _extract_same_as(self, chunk: Chunk) -> None:
        job = self.store.get_job(chunk.id, "same_as")
        if job is None:
            raise ValueError(f"same_as job missing for chunk: {chunk.id}")
        candidates = self._same_as_candidates(chunk)
        if not candidates:
            logger.info("ingest same_as skipped chunk_id=%s candidates=0", chunk.id)
            return
        cached = self.store.get_cache(job["cache_key"])
        if cached is not None:
            extraction = SameAsExtraction.model_validate(cached)
            logger.info("ingest cache hit phase=same_as chunk_id=%s candidates=%d same_as=%d", chunk.id, len(candidates), len(extraction.same_as))
            self._store_supported_same_as(chunk, extraction, candidates)
            return
        prompt = self.same_as_prompt.render(
            section_id=chunk.section_id,
            chunk_id=chunk.id,
            candidates_json=json.dumps(candidates, ensure_ascii=False, indent=2),
        )
        logger.info("ingest llm request phase=same_as chunk_id=%s section_id=%s prompt_version=%s candidates=%d chars=%d", chunk.id, chunk.section_id, self.same_as_prompt.version, len(candidates), len(prompt))
        started_at = time.monotonic()
        response = self.llm.complete_json(prompt)
        extraction = SameAsExtraction.model_validate(response)
        logger.info("ingest llm response phase=same_as chunk_id=%s same_as=%d duration=%.2fs", chunk.id, len(extraction.same_as), time.monotonic() - started_at)
        self._validate_extraction_scope(chunk, extraction.section_id, extraction.chunk_id)
        self.store.put_cache(
            job["cache_key"],
            self.same_as_prompt.version,
            self.llm.model,
            {"prompt": prompt, "candidates": candidates},
            extraction.model_dump(),
        )
        self._store_supported_same_as(chunk, extraction, candidates)

    def _process_embedding(self, chunk: Chunk) -> None:
        if not self.store.job_needs_run(chunk.id, "embedding"):
            return
        if not self._jobs_done(chunk, ("nodes", "edges", "same_as")):
            logger.info("ingest embedding waiting for graph dependencies chunk_id=%s", chunk.id)
            return
        self._run_with_retry(chunk, "embedding", lambda: self._embed_chunk(chunk))

    def _embed_chunk(self, chunk: Chunk) -> None:
        records = self.store.embedding_records(standard_id=chunk.standard_id, chunk_id=chunk.id)
        logger.info("ingest embedding upsert started chunk_id=%s records=%d", chunk.id, len(records))
        started_at = time.monotonic()
        self.vector_store.upsert_records(records, self.embedder)
        logger.info("ingest embedding upsert completed chunk_id=%s records=%d duration=%.2fs", chunk.id, len(records), time.monotonic() - started_at)

    def _jobs_done(self, chunk: Chunk, phases: tuple[str, ...]) -> bool:
        return all((job := self.store.get_job(chunk.id, phase)) is not None and job["status"] == "done" for phase in phases)

    def _run_with_retry(self, chunk: Chunk, phase: str, work) -> bool:
        job = self.store.get_job(chunk.id, phase)
        if job and job["status"] == "failed":
            self.store.reset_failed_job(chunk.id, phase)
        for attempt in range(1, self.retry_max_attempts + 1):
            self.store.mark_job_running(chunk.id, phase)
            logger.info("ingest job started phase=%s chunk_id=%s attempt=%d/%d", phase, chunk.id, attempt, self.retry_max_attempts)
            started_at = time.monotonic()
            try:
                work()
                self.store.mark_job_done(chunk.id, phase)
                logger.info("ingest job completed phase=%s chunk_id=%s attempt=%d duration=%.2fs", phase, chunk.id, attempt, time.monotonic() - started_at)
                return True
            except Exception as exc:
                self.store.mark_job_failed(chunk.id, phase, str(exc))
                logger.warning(
                    "ingest job failed phase=%s chunk_id=%s attempt=%d/%d error=%s",
                    phase,
                    chunk.id,
                    attempt,
                    self.retry_max_attempts,
                    exc,
                )
                if attempt >= self.retry_max_attempts:
                    return False
                time.sleep(self.retry_backoff_seconds * (2 ** (attempt - 1)))
        return False

    def _load_node_extraction(self, chunk: Chunk) -> tuple[NodeExtraction | None, dict[str, str]]:
        job = self.store.get_job(chunk.id, "nodes")
        if job is None:
            raise ValueError(f"nodes job missing for chunk: {chunk.id}")
        cached = self.store.get_cache(job["cache_key"])
        if cached is not None:
            extraction = NodeExtraction.model_validate(cached)
            return extraction, {node.local_id: self._global_node_id(chunk, node.local_id) for node in extraction.nodes}
        nodes = self.store.list_nodes(standard_id=chunk.standard_id, section_id=chunk.section_id)
        chunk_nodes = [node for node in nodes if node["chunk_id"] == chunk.id]
        if not chunk_nodes:
            return None, {}
        extraction_nodes = []
        local_to_global = {}
        for node in chunk_nodes:
            local_id = node["id"].split("::")[-1]
            local_to_global[local_id] = node["id"]
            extraction_nodes.append(
                {
                    "local_id": local_id,
                    "type": node["type"],
                    "name": node["name"],
                    "artifact_type": node["artifact_type"],
                    "description": node["description"],
                    "keywords": node["keywords"],
                    "extra": node["extra"],
                    "evidence": node["evidence"],
                    "section_id": node["section_id"],
                }
            )
        return NodeExtraction(section_id=chunk.section_id, chunk_id=chunk.id, nodes=extraction_nodes), local_to_global

    def _section_prompt_context(self, chunk: Chunk) -> dict[str, str]:
        sections = self.store.list_sections(chunk.standard_id)
        lookup = {section["id"]: section for section in sections}
        section = lookup.get(chunk.section_id) or self.store.get_section(chunk.section_id) or {}
        path: list[str] = []
        current = section
        while current:
            label = " ".join(part for part in [current.get("number", ""), current.get("title", "")] if part).strip()
            if label:
                path.append(label)
            parent_id = current.get("parent_id")
            current = lookup.get(parent_id) if parent_id else None
        path.reverse()
        parent = lookup.get(section.get("parent_id")) if section else None
        parent_label = " ".join(part for part in [parent.get("number", ""), parent.get("title", "")] if part).strip() if parent else ""
        return {
            "section_id": chunk.section_id,
            "section_number": str(section.get("number", "")),
            "section_title": str(section.get("title", "")),
            "section_path": " > ".join(path),
            "parent_section": parent_label,
        }

    def _same_as_candidates(self, chunk: Chunk) -> list[dict[str, Any]]:
        chunk_nodes = [node for node in self.store.list_nodes(chunk.standard_id, section_id=chunk.section_id) if node["chunk_id"] == chunk.id]
        all_nodes = self.store.list_nodes(chunk.standard_id)
        candidates: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for source in chunk_nodes:
            source_terms = _node_terms(source)
            for target in all_nodes:
                if source["id"] == target["id"] or source["type"] != target["type"]:
                    continue
                if source["section_id"] == target["section_id"] and source["chunk_id"] == target["chunk_id"]:
                    continue
                pair = tuple(sorted([source["id"], target["id"]]))
                if pair in seen:
                    continue
                if source_terms & _node_terms(target):
                    seen.add(pair)
                    candidates.append(
                        {
                            "source_node_id": source["id"],
                            "source_name": source["name"],
                            "source_evidence": source["evidence"],
                            "target_node_id": target["id"],
                            "target_name": target["name"],
                            "target_evidence": target["evidence"],
                        }
                    )
        return candidates

    def _store_supported_same_as(
        self,
        chunk: Chunk,
        extraction: SameAsExtraction,
        candidates: list[dict[str, Any]],
    ) -> None:
        allowed = {(candidate["source_node_id"], candidate["target_node_id"]) for candidate in candidates}
        allowed |= {(target, source) for source, target in allowed}
        supported = [
            SameAsCandidate(
                source_node_id=edge.source_node_id,
                target_node_id=edge.target_node_id,
                evidence=edge.evidence,
                description=edge.description,
            )
            for edge in extraction.same_as
            if (edge.source_node_id, edge.target_node_id) in allowed
        ]
        self.store.insert_same_as_edges(chunk.standard_id, chunk.section_id, chunk.id, supported)

    @staticmethod
    def _global_node_id(chunk: Chunk, local_id: str) -> str:
        from standardrag.ids import node_id

        return node_id(chunk.id, local_id)

    @staticmethod
    def _validate_extraction_scope(chunk: Chunk, section_id: str, chunk_id: str) -> None:
        if section_id != chunk.section_id:
            raise ValueError(f"extraction section mismatch: expected {chunk.section_id}, got {section_id}")
        if chunk_id != chunk.id:
            raise ValueError(f"extraction chunk mismatch: expected {chunk.id}, got {chunk_id}")


def _node_terms(node: dict[str, Any]) -> set[str]:
    terms = {_normalize_name(node["name"])}
    for keyword in node.get("keywords", []):
        terms.add(_normalize_name(keyword))
    return {term for term in terms if term}


def _normalize_name(name: str) -> str:
    return "".join(ch for ch in name.lower().strip() if not ch.isspace())
