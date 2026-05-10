from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from standardrag.chunking import estimate_token_count
from standardrag.db import SQLiteStore
from standardrag.documents import Chunk, ParsedSection
from standardrag.embeddings import EmbeddingClient
from standardrag.ids import chunk_id, text_hash
from standardrag.section_summary import build_section_summary_text, compute_tfidf_keywords
from standardrag.standard_chunking import TiktokenTokenizer
from standardrag.tree_parser import parse_markdown_tree_standard
from standardrag.vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TreeIngestResult:
    standard_id: str
    section_count: int
    leaf_section_count: int
    chunk_count: int
    max_chunk_tokens: int


class TreeIngestor:
    def __init__(
        self,
        store: SQLiteStore,
        vector_store: VectorStore,
        embedder: EmbeddingClient,
        *,
        max_chunk_tokens: int = 1200,
        overlap_tokens: int = 100,
        include_section_heading_in_chunk: bool = True,
    ):
        self.store = store
        self.vector_store = vector_store
        self.embedder = embedder
        self.max_chunk_tokens = max_chunk_tokens
        self.overlap_tokens = overlap_tokens
        self.include_section_heading_in_chunk = include_section_heading_in_chunk
        self.tokenizer = TiktokenTokenizer()

    def ingest_file(self, path: Path, *, replace_existing: bool = False) -> TreeIngestResult:
        return self.ingest_markdown(path.read_text(encoding="utf-8"), source_path=str(path), replace_existing=replace_existing)

    def ingest_markdown(self, markdown: str, *, source_path: str = "", replace_existing: bool = False) -> TreeIngestResult:
        standard = parse_markdown_tree_standard(markdown, source_path=source_path)
        logger.info("tree ingest parse completed standard_id=%s sections=%d", standard.id, len(standard.sections))

        self.store.init_db()

        existing_sections: list[dict] = []
        existing_chunks: list[dict] = []
        existing_summaries: list[dict] = []
        if not replace_existing:
            # For incremental updates: we want to avoid re-embedding unchanged chunks,
            # and also prune sections/chunks that disappeared from the new parse.
            existing_sections = self.store.list_sections(standard_id=standard.id)
            existing_chunks = self.store.list_chunks(standard_id=standard.id)
            existing_summaries = self.store.list_section_summaries(standard_id=standard.id)

        if replace_existing:
            self.store.delete_standard(standard.id, delete_generated_entries=True)
            self.vector_store.delete_by_standard(standard.id)

        self.store.upsert_standard(standard)
        self.store.upsert_sections(standard.sections)

        leaf_sections = _leaf_sections(standard.sections)
        chunks = create_leaf_section_chunks(
            leaf_sections,
            max_chunk_tokens=self.max_chunk_tokens,
            overlap_tokens=self.overlap_tokens,
            tokenizer=self.tokenizer,
            include_section_heading_in_chunk=self.include_section_heading_in_chunk,
        )
        self.store.upsert_chunks(chunks)

        # Incremental maintenance (when not replacing): prune removed ids and only re-embed changed chunks.
        chunks_to_embed = chunks
        if not replace_existing and (existing_sections or existing_chunks):
            existing_section_ids = {str(s.get("id") or "") for s in existing_sections}
            new_section_ids = {s.id for s in standard.sections}
            sections_to_delete = sorted(sid for sid in existing_section_ids - new_section_ids if sid)

            existing_chunk_ids = {str(c.get("id") or "") for c in existing_chunks}
            new_chunk_ids = {c.id for c in chunks}
            chunks_to_delete = sorted(cid for cid in existing_chunk_ids - new_chunk_ids if cid)

            if chunks_to_delete:
                # Remove vectors for deleted chunks.
                self.vector_store.delete_ids([f"vector::chunk::{cid}" for cid in chunks_to_delete])
                # Remove stale generated entries referencing deleted chunks.
                self.store.delete_chunk_ids(chunks_to_delete)

            if sections_to_delete:
                self.store.delete_section_ids(sections_to_delete)

            existing_hash_by_id = {str(c.get("id") or ""): str(c.get("text_hash") or "") for c in existing_chunks}
            chunks_to_embed = [chunk for chunk in chunks if existing_hash_by_id.get(chunk.id) != chunk.text_hash]

        chunk_records = [
            {
                "id": f"vector::chunk::{chunk.id}",
                "object_type": "chunk",
                "object_id": chunk.id,
                "standard_id": chunk.standard_id,
                "section_id": chunk.section_id,
                "text": chunk.text,
                "metadata": {
                    "chunk_id": chunk.id,
                    "section_id": chunk.section_id,
                    "order_index": chunk.order_index,
                    "token_count": chunk.token_count,
                },
            }
            for chunk in chunks_to_embed
        ]
        if chunk_records:
            self.vector_store.upsert_records(chunk_records, self.embedder)

        # A1: Build ancestor/community summaries (deterministic), store hashes, and embed only changed.
        summary_rows = _build_section_summary_rows(standard.sections)
        self.store.upsert_section_summaries(summary_rows)

        existing_summary_hash = {str(s.get("section_id") or ""): str(s.get("text_hash") or "") for s in existing_summaries}
        existing_summary_ids = set(existing_summary_hash.keys())
        new_summary_ids = {str(row["section_id"]) for row in summary_rows}
        summaries_to_delete = sorted(sid for sid in (existing_summary_ids - new_summary_ids) if sid)
        if summaries_to_delete:
            self.vector_store.delete_ids([f"vector::section_summary::{sid}" for sid in summaries_to_delete])
            self.store.delete_section_summary_ids(summaries_to_delete)

        summary_records = [
            {
                "id": f"vector::section_summary::{row['section_id']}",
                "object_type": "section_summary",
                "object_id": row["section_id"],
                "standard_id": row["standard_id"],
                "section_id": row["section_id"],
                "text": row.get("text") or "",
                "metadata": {"section_id": row["section_id"]},
            }
            for row in summary_rows
            if replace_existing or existing_summary_hash.get(str(row["section_id"])) != str(row.get("text_hash") or "")
        ]
        if summary_records:
            self.vector_store.upsert_records(summary_records, self.embedder)

        return TreeIngestResult(
            standard_id=standard.id,
            section_count=len(standard.sections),
            leaf_section_count=len(leaf_sections),
            chunk_count=len(chunks),
            max_chunk_tokens=max((chunk.token_count for chunk in chunks), default=0),
        )


def _build_section_summary_rows(sections: list[ParsedSection]) -> list[dict[str, object]]:
    # Non-leaf sections (ancestors)
    parent_ids = {section.parent_id for section in sections if section.parent_id}

    # We only build summaries for level-2 nodes (x.y). Level-1 chapter summaries (x)
    # are too broad and tend to over-boost entire chapters.
    non_leaf = [section for section in sections if section.id in parent_ids and section.level == 2]
    non_leaf.sort(key=lambda s: s.order_index)

    if not non_leaf:
        return []

    by_id = {sec.id: sec for sec in sections}

    # Build children index
    children: dict[str | None, list[ParsedSection]] = {}
    for sec in sections:
        children.setdefault(sec.parent_id, []).append(sec)
    for k in list(children.keys()):
        children[k].sort(key=lambda s: s.order_index)

    def descendant_title_lines(section_id: str, *, max_nodes: int = 80) -> list[str]:
        out: list[str] = []
        q: list[str] = [section_id]
        while q and len(out) < max_nodes:
            sid = q.pop(0)
            for ch in children.get(sid, []):
                out.append(f"{ch.number} {ch.title}".strip())
                q.append(ch.id)
                if len(out) >= max_nodes:
                    break
        return out

    def descendant_leaf_texts(section_id: str, *, max_leaves: int = 120, max_chars: int = 20000) -> str:
        parts: list[str] = []
        q: list[str] = [section_id]
        leaf_count = 0
        char_count = 0
        while q and leaf_count < max_leaves and char_count < max_chars:
            sid = q.pop(0)
            chs = children.get(sid, [])
            if not chs:
                sec = by_id.get(sid)
                if sec:
                    t = sec.text.strip()
                    if t:
                        parts.append(t)
                        char_count += len(t)
                leaf_count += 1
                continue
            for ch in chs:
                q.append(ch.id)
        return "\n".join(parts)

    # Prepare docs for TF-IDF
    docs_by_id: dict[str, str] = {}
    child_lines_by_id: dict[str, list[str]] = {}
    for sec in non_leaf:
        child_lines = descendant_title_lines(sec.id, max_nodes=120)
        child_lines_by_id[sec.id] = child_lines
        leaf_blob = descendant_leaf_texts(sec.id)
        docs_by_id[sec.id] = f"{sec.number} {sec.title}\n" + "\n".join(child_lines) + "\n" + leaf_blob

    keywords_by_id = compute_tfidf_keywords(docs_by_id, top_n=24)

    rows: list[dict[str, object]] = []
    for sec in non_leaf:
        summary_text = build_section_summary_text(
            number=sec.number,
            title=sec.title,
            child_lines=child_lines_by_id.get(sec.id) or [],
            keywords=keywords_by_id.get(sec.id) or [],
            max_children=35,
            max_keywords=24,
        )
        rows.append(
            {
                "section_id": sec.id,
                "standard_id": sec.standard_id,
                "text": summary_text,
                "text_hash": text_hash(summary_text),
            }
        )
    return rows


def _leaf_sections(sections: list[ParsedSection]) -> list[ParsedSection]:
    parent_ids = {section.parent_id for section in sections if section.parent_id}
    leaves = [section for section in sections if section.id not in parent_ids]
    leaves.sort(key=lambda section: section.order_index)
    return leaves


def create_leaf_section_chunks(
    leaf_sections: list[ParsedSection],
    *,
    max_chunk_tokens: int,
    overlap_tokens: int,
    tokenizer: TiktokenTokenizer,
    include_section_heading_in_chunk: bool,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    order_index = 0
    for section in leaf_sections:
        base_text = section.text.strip()
        if not include_section_heading_in_chunk:
            # Drop the first line if it looks like "number title".
            lines = base_text.split("\n")
            if lines and lines[0].strip().startswith(section.number):
                base_text = "\n".join(lines[1:]).lstrip("\n")

        parts = _split_by_tokens(tokenizer, base_text, max_chunk_tokens=max_chunk_tokens, overlap_tokens=overlap_tokens)
        for part in parts:
            token_count = len(tokenizer.encode(part)) if part else estimate_token_count(part)
            chunks.append(
                Chunk(
                    id=chunk_id(section.id, order_index),
                    standard_id=section.standard_id,
                    section_id=section.id,
                    order_index=order_index,
                    text=part.strip(),
                    text_hash=text_hash(part),
                    token_count=token_count,
                )
            )
            order_index += 1
    return chunks


def _split_by_tokens(tokenizer: TiktokenTokenizer, text: str, *, max_chunk_tokens: int, overlap_tokens: int) -> list[str]:
    text = text.strip()
    if not text:
        return [""]
    tokens = tokenizer.encode(text)
    if len(tokens) <= max_chunk_tokens:
        return [text]
    if overlap_tokens >= max_chunk_tokens:
        raise ValueError("overlap_tokens must be smaller than max_chunk_tokens")

    parts: list[str] = []
    step = max_chunk_tokens - overlap_tokens
    start = 0
    while start < len(tokens):
        end = min(start + max_chunk_tokens, len(tokens))
        parts.append(tokenizer.decode(tokens[start:end]).strip())
        if end >= len(tokens):
            break
        start += step
    return parts
