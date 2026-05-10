from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from standardrag.db import SQLiteStore
from standardrag.embeddings import EmbeddingClient
from standardrag.standard_chunking import TiktokenTokenizer
from standardrag.vector_store import VectorStore


@dataclass(frozen=True)
class TreeChunkHit:
    chunk_id: str
    standard_id: str
    section_id: str
    section_number: str
    section_title: str
    distance: float
    text: str
    source: str  # seed | neighbor | ancestor


@dataclass(frozen=True)
class TreeQueryResult:
    query: str
    standard_id: str | None
    hits: list[TreeChunkHit]

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "standard_id": self.standard_id,
            "hits": [
                {
                    "chunk_id": hit.chunk_id,
                    "standard_id": hit.standard_id,
                    "section_id": hit.section_id,
                    "section_number": hit.section_number,
                    "section_title": hit.section_title,
                    "distance": hit.distance,
                    "text": hit.text,
                    "source": hit.source,
                }
                for hit in self.hits
            ],
        }


class TreeQueryService:
    def __init__(self, store: SQLiteStore, vector_store: VectorStore, embedder: EmbeddingClient):
        self.store = store
        self.vector_store = vector_store
        self.embedder = embedder

    def query(
        self,
        question: str,
        *,
        standard_id: str | None = None,
        top_k: int = 8,
        expand: bool = True,
        neighbor_hops: int = 2,
        sibling_full_threshold: int = 7,
        up_hops: int = 2,
        expansion_token_budget: int = 1500,
    ) -> TreeQueryResult:
        vector = self.embedder.embed_text(question)
        retrieval_k = max(top_k * 12, top_k)
        # Keep a larger seed pool than the final top_k so expansion can pull in
        # procedure-adjacent clauses that may rank slightly lower.
        seed_k = max(top_k * 3, top_k)

        raw_chunk_hits = self.vector_store.search(vector, retrieval_k, where="object_type = 'chunk'")
        raw_summary_hits = self.vector_store.search(vector, max(top_k * 6, top_k), where="object_type = 'section_summary'")

        # A1 boost (adaptive): pick ONLY the single best-matching summary, and scale the boost
        # by the query's own chunk-distance distribution so it is robust across embedding models.
        # Tunable via env vars for eval/search.
        import os

        sim_threshold = float(os.getenv("STANDARDRAG_A1_SUMMARY_SIM_THRESHOLD", "0.48"))

        best_summary_section_id = ""
        best_summary_sim = 0.0
        for hit in raw_summary_hits:
            if standard_id is not None and hit.get("standard_id") != standard_id:
                continue
            sid = str(hit.get("object_id") or hit.get("section_id") or "")
            if not sid:
                continue
            sim = 1.0 - float(hit.get("_distance") or 0.0)
            if sim < sim_threshold:
                continue
            if sim > best_summary_sim:
                best_summary_sim = sim
                best_summary_section_id = sid

        parent_of: dict[str, str | None] = {}
        if best_summary_section_id:
            sections_all = self.store.list_sections(standard_id=standard_id)
            parent_of = {str(s.get("id") or ""): (str(s.get("parent_id")) if s.get("parent_id") is not None else None) for s in sections_all}

        def is_descendant_or_self(section_id: str, ancestor_id: str) -> bool:
            if not ancestor_id:
                return False
            sid = section_id
            hops = 0
            while sid and hops < 12:
                if sid == ancestor_id:
                    return True
                sid = parent_of.get(sid) or ""
                hops += 1
            return False

        def quantile(sorted_values: list[float], q: float) -> float:
            if not sorted_values:
                return 0.0
            if q <= 0:
                return float(sorted_values[0])
            if q >= 1:
                return float(sorted_values[-1])
            pos = (len(sorted_values) - 1) * q
            lo = int(pos)
            hi = min(lo + 1, len(sorted_values) - 1)
            w = pos - lo
            return float(sorted_values[lo] * (1.0 - w) + sorted_values[hi] * w)

        # Collect chunk candidates (also gives us a per-query distance scale).
        chunk_candidates: list[tuple[float, dict[str, Any], dict[str, Any]]] = []  # (raw_distance, hit, chunk_row)
        for hit in raw_chunk_hits:
            if standard_id is not None and hit.get("standard_id") != standard_id:
                continue
            chunk_id = str(hit.get("object_id") or "")
            chunk = self.store.get_chunk(chunk_id) if chunk_id else None
            if not chunk:
                continue
            d = float(hit.get("_distance") or 0.0)
            chunk_candidates.append((d, dict(hit), chunk))

        raw_distances = [d for d, _, _ in chunk_candidates]
        raw_distances.sort()

        # Robust scale: IQR of retrieved chunk distances.
        q25 = quantile(raw_distances, 0.25)
        q75 = quantile(raw_distances, 0.75)
        scale_iqr = max(0.0, q75 - q25)

        # Boundary gap around the seed cutoff (controls how aggressive boost can be).
        gap = 0.0
        if len(raw_distances) >= 2:
            idx = min(seed_k, len(raw_distances) - 1)
            gap = max(0.0, raw_distances[idx] - raw_distances[idx - 1])

        # Hyperparams in normalized units (tunable via env vars).
        alpha = float(os.getenv("STANDARDRAG_A1_ALPHA", "0.25"))  # boost <= alpha * IQR
        beta = float(os.getenv("STANDARDRAG_A1_BETA", "2.0"))    # boost <= beta * boundary gap

        def boost_amount(sim: float) -> float:
            if sim <= sim_threshold:
                return 0.0
            if scale_iqr <= 0.0 and gap <= 0.0:
                return 0.0
            # Normalize similarity above threshold.
            g = (sim - sim_threshold) / max(1e-9, (1.0 - sim_threshold))
            if g < 0.0:
                g = 0.0
            if g > 1.0:
                g = 1.0
            raw = alpha * scale_iqr * g
            if gap > 0.0:
                raw = min(raw, beta * gap)
            return max(0.0, raw)

        boost_d = boost_amount(best_summary_sim) if best_summary_section_id else 0.0

        boosted_chunk_hits: list[dict[str, Any]] = []
        for raw_d, hit, chunk in chunk_candidates:
            d = raw_d
            if boost_d > 0.0 and is_descendant_or_self(str(chunk.get("section_id") or ""), best_summary_section_id):
                d = max(0.0, d - boost_d)
            hit["_distance"] = d
            boosted_chunk_hits.append(hit)

        boosted_chunk_hits.sort(key=lambda h: float(h.get("_distance") or 0.0))
        filtered = boosted_chunk_hits[:seed_k]

        seed_hits: list[TreeChunkHit] = []
        for hit in filtered:
            chunk_id = str(hit.get("object_id") or "")
            if not chunk_id:
                continue
            chunk = self.store.get_chunk(chunk_id)
            if not chunk:
                continue
            section = self.store.get_section(chunk["section_id"]) or {}
            seed_hits.append(
                TreeChunkHit(
                    chunk_id=chunk["id"],
                    standard_id=chunk["standard_id"],
                    section_id=chunk["section_id"],
                    section_number=str(section.get("number") or ""),
                    section_title=str(section.get("title") or ""),
                    distance=float(hit.get("_distance") or 0.0),
                    text=str(chunk.get("text") or ""),
                    source="seed",
                )
            )

        hits = seed_hits
        if expand and seed_hits:
            hits = _expand_hits(
                self.store,
                seed_hits,
                neighbor_hops=neighbor_hops,
                sibling_full_threshold=sibling_full_threshold,
                up_hops=up_hops,
                token_budget=expansion_token_budget,
                seed_expand_limit=top_k,
            )

        return TreeQueryResult(query=question, standard_id=standard_id, hits=hits)


_TOKENIZER = TiktokenTokenizer()


def _estimate_tokens(text: str) -> int:
    try:
        return len(_TOKENIZER.encode(text))
    except Exception:
        return max(1, len(text) // 4)


def _truncate_by_tokens(text: str, max_tokens: int) -> str:
    preview_tokens = _TOKENIZER.encode(text)[:max_tokens]
    return _TOKENIZER.decode(preview_tokens).rstrip()


def _expand_hits(
    store: SQLiteStore,
    seed_hits: list[TreeChunkHit],
    *,
    neighbor_hops: int,
    sibling_full_threshold: int,
    up_hops: int,
    token_budget: int,
    seed_expand_limit: int,
) -> list[TreeChunkHit]:
    expanded: list[TreeChunkHit] = list(seed_hits)
    seen_chunk_ids = {hit.chunk_id for hit in seed_hits}

    hits_by_standard: dict[str, list[TreeChunkHit]] = {}
    for hit in seed_hits:
        hits_by_standard.setdefault(hit.standard_id, []).append(hit)

    for standard_id, hits in hits_by_standard.items():
        # Budget is per-standard so one standard can't starve another.
        used_neighbor_tokens = 0
        used_ancestor_tokens = 0

        neighbor_budget = token_budget
        ancestor_budget = min(200, max(80, token_budget // 6))
        # Cap any single neighbor chunk; if it is larger we include a token-truncated preview.
        neighbor_item_max_tokens = max(300, min(1200, token_budget - ancestor_budget))

        sections = store.list_sections(standard_id=standard_id)
        if not sections:
            continue

        sections_by_id = {str(section["id"]): section for section in sections}
        children_by_parent: dict[str | None, list[dict[str, Any]]] = {}
        for section in sections:
            children_by_parent.setdefault(section.get("parent_id"), []).append(section)
        for children in children_by_parent.values():
            children.sort(key=lambda s: int(s.get("order_index") or 0))

        def iter_neighbors(section_id: str) -> list[dict[str, Any]]:
            section = sections_by_id.get(section_id)
            if not section:
                return []
            parent_id = section.get("parent_id")
            siblings = children_by_parent.get(parent_id) or []
            if not siblings:
                return []

            if len(siblings) <= sibling_full_threshold:
                return [sib for sib in siblings if sib.get("id") != section_id]

            idx = next((i for i, sib in enumerate(siblings) if sib.get("id") == section_id), None)
            if idx is None:
                return []

            out: list[dict[str, Any]] = []
            for delta in range(1, neighbor_hops + 1):
                if idx - delta >= 0:
                    out.append(siblings[idx - delta])
                if idx + delta < len(siblings):
                    out.append(siblings[idx + delta])
            return out

        def iter_ancestors(section_id: str) -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            current = sections_by_id.get(section_id)
            steps = 0
            while current and steps < up_hops:
                parent_id = current.get("parent_id")
                if not parent_id:
                    break
                parent = sections_by_id.get(parent_id)
                if not parent:
                    break
                out.append(parent)
                current = parent
                steps += 1
            return out

        # Seed order (retrieval rank) deterministic.
        seed_section_ids: list[str] = []
        for hit in hits:
            if hit.section_id not in seed_section_ids:
                seed_section_ids.append(hit.section_id)

        # Expand only top-N seeds per standard.
        # Policy: expand the top_k seed sections (per standard).
        limit = max(1, int(seed_expand_limit))
        limit = min(limit, len(seed_section_ids))
        seed_section_ids = seed_section_ids[:limit]
        per_seed_neighbor_budget = max(200, neighbor_budget // max(1, limit))

        # Neighbor expansion: process seed-by-seed so one huge neighbor can't starve later seeds.
        for seed_section_id in seed_section_ids:
            used_seed_tokens = 0
            for sec in iter_neighbors(seed_section_id):
                if used_neighbor_tokens >= neighbor_budget or used_seed_tokens >= per_seed_neighbor_budget:
                    break

                sec_id = str(sec.get("id") or "")
                if not sec_id:
                    continue

                # Prefer chunk evidence when available.
                chunks = store.list_chunks(section_id=sec_id)
                if chunks:
                    for chunk in chunks:
                        if used_neighbor_tokens >= neighbor_budget or used_seed_tokens >= per_seed_neighbor_budget:
                            break
                        cid = str(chunk.get("id") or "")
                        if not cid or cid in seen_chunk_ids:
                            continue

                        text = str(chunk.get("text") or "")
                        if not text:
                            continue

                        tokens = _estimate_tokens(text)
                        max_tokens_allowed = min(
                            neighbor_item_max_tokens,
                            max(0, neighbor_budget - used_neighbor_tokens),
                            max(0, per_seed_neighbor_budget - used_seed_tokens),
                        )
                        if max_tokens_allowed <= 0:
                            continue
                        if tokens > max_tokens_allowed:
                            text = _truncate_by_tokens(text, max_tokens_allowed)
                            tokens = _estimate_tokens(text)
                            if tokens > max_tokens_allowed:
                                continue

                        section = sections_by_id.get(sec_id) or {}
                        expanded.append(
                            TreeChunkHit(
                                chunk_id=cid,
                                standard_id=standard_id,
                                section_id=sec_id,
                                section_number=str(section.get("number") or ""),
                                section_title=str(section.get("title") or ""),
                                distance=1.0,
                                text=text,
                                source="neighbor",
                            )
                        )
                        seen_chunk_ids.add(cid)
                        used_neighbor_tokens += tokens
                        used_seed_tokens += tokens
                else:
                    # Non-leaf neighbor: include its section text.
                    text = str(sec.get("text") or "")
                    if not text:
                        continue
                    tokens = _estimate_tokens(text)
                    max_tokens_allowed = min(
                        neighbor_item_max_tokens,
                        max(0, neighbor_budget - used_neighbor_tokens),
                        max(0, per_seed_neighbor_budget - used_seed_tokens),
                    )
                    if max_tokens_allowed <= 0:
                        continue
                    if tokens > max_tokens_allowed:
                        text = _truncate_by_tokens(text, max_tokens_allowed)
                        tokens = _estimate_tokens(text)
                        if tokens > max_tokens_allowed:
                            continue

                    pseudo_id = f"context::section::{sec_id}"
                    if pseudo_id in seen_chunk_ids:
                        continue

                    expanded.append(
                        TreeChunkHit(
                            chunk_id=pseudo_id,
                            standard_id=standard_id,
                            section_id=sec_id,
                            section_number=str(sec.get("number") or ""),
                            section_title=str(sec.get("title") or ""),
                            distance=1.0,
                            text=text,
                            source="neighbor",
                        )
                    )
                    seen_chunk_ids.add(pseudo_id)
                    used_neighbor_tokens += tokens
                    used_seed_tokens += tokens

        # Ancestor expansion: small, separate budget.
        ancestor_ids_seen: set[str] = set()
        for seed_section_id in seed_section_ids:
            for sec in iter_ancestors(seed_section_id):
                if used_ancestor_tokens >= ancestor_budget:
                    break

                sec_id = str(sec.get("id") or "")
                if not sec_id or sec_id in ancestor_ids_seen:
                    continue
                ancestor_ids_seen.add(sec_id)

                text = str(sec.get("text") or "")
                if not text:
                    continue
                tokens = _estimate_tokens(text)
                if used_ancestor_tokens + tokens > ancestor_budget:
                    continue

                pseudo_id = f"context::section::{sec_id}"
                if pseudo_id in seen_chunk_ids:
                    continue

                expanded.append(
                    TreeChunkHit(
                        chunk_id=pseudo_id,
                        standard_id=standard_id,
                        section_id=sec_id,
                        section_number=str(sec.get("number") or ""),
                        section_title=str(sec.get("title") or ""),
                        distance=1.0,
                        text=text,
                        source="ancestor",
                    )
                )
                seen_chunk_ids.add(pseudo_id)
                used_ancestor_tokens += tokens

    return expanded

