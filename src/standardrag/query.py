from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Literal

EvidenceScope = Literal["local", "full"]
ProcedureScope = EvidenceScope
Facet = Literal["definition", "procedure", "condition", "source"]

from standardrag.db import SQLiteStore
from standardrag.embeddings import EmbeddingClient
from standardrag.vector_store import VectorStore


@dataclass(frozen=True)
class AnswerPlan:
    primary_view: Literal["concept_definition", "procedure", "condition", "section_summary"]
    primary_anchor_id: str | None = None
    primary_section_id: str | None = None
    source: str = "fallback"

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary_view": self.primary_view,
            "primary_anchor_id": self.primary_anchor_id,
            "primary_section_id": self.primary_section_id,
            "source": self.source,
        }


@dataclass(frozen=True)
class FacetPlan:
    requested: Facet
    resolved: Facet
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "resolved": self.resolved,
            "fallback_reason": self.fallback_reason,
        }


@dataclass(frozen=True)
class EvidenceBundle:
    query: str
    topic_id: str
    topic_label: str
    facet: FacetPlan
    sections: list[dict[str, Any]]
    chunks: list[dict[str, Any]]
    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    primary_anchor_id: str | None
    primary_section_id: str | None
    diagnostics: list[str]
    discarded_topics: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "topic_id": self.topic_id,
            "topic_label": self.topic_label,
            "facet": self.facet.to_dict(),
            "sections": self.sections,
            "chunks": self.chunks,
            "nodes": self.nodes,
            "edges": self.edges,
            "primary_anchor_id": self.primary_anchor_id,
            "primary_section_id": self.primary_section_id,
            "diagnostics": self.diagnostics,
            "discarded_topics": self.discarded_topics,
        }


@dataclass(frozen=True)
class QueryResult:
    query: str
    rendered: str
    sources: list[dict[str, Any]]
    debug: dict[str, Any] | None = None

    def to_dict(self, debug: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query": self.query,
            "rendered": self.rendered,
            "sources": self.sources,
        }
        if debug:
            payload["debug"] = self.debug or {}
        return payload


class QueryService:
    def __init__(self, store: SQLiteStore, vector_store: VectorStore, embedder: EmbeddingClient):
        self.store = store
        self.vector_store = vector_store
        self.embedder = embedder

    def query(
        self,
        question: str,
        top_k: int = 8,
        debug: bool = False,
        scope: EvidenceScope = "local",
        hops: int = 3,
        procedure_scope: ProcedureScope | None = None,
    ) -> QueryResult:
        if procedure_scope is not None:
            scope = procedure_scope
        if scope not in {"local", "full"}:
            raise ValueError("scope must be 'local' or 'full'")
        if hops < 0:
            raise ValueError("hops must be greater than or equal to 0")
        vector = self.embedder.embed_text(question)
        retrieval_k = max(top_k * 6, top_k)
        vector_hits = self.vector_store.search(vector, retrieval_k)
        lexical_hits = self._lexical_hits(question, retrieval_k)
        raw_hits = _dedupe_hits([*vector_hits, *lexical_hits])
        hits = self._collapse_same_as_hits(question, raw_hits, top_k)

        node_ids, edge_ids, chunk_ids, section_ids = self._objects_from_hits(hits)
        adjacent_edges = [edge for edge in self.store.adjacent_edges(node_ids) if edge["edge_type"] != "same_as"]
        for edge in adjacent_edges:
            edge_ids.add(edge["id"])
            if edge["source_id"].startswith("node::"):
                node_ids.add(edge["source_id"])
            if edge["target_id"].startswith("node::"):
                node_ids.add(edge["target_id"])

        nodes = self.store.nodes_by_ids(node_ids)
        edges = [edge for edge in self.store.list_edges() if edge["id"] in edge_ids]
        chunks = self.store.chunks_by_ids(chunk_ids | {node["chunk_id"] for node in nodes if node.get("chunk_id")})
        for node in nodes:
            section_ids.add(node["section_id"])
        for edge in edges:
            section_ids.add(edge["section_id"])
            if edge.get("chunk_id"):
                chunk_ids.add(edge["chunk_id"])
        sections = [section for section in self.store.list_sections() if section["id"] in section_ids]
        answer_plan = self._plan_answer(question, hits, nodes, edges)
        if answer_plan.primary_anchor_id and answer_plan.primary_anchor_id not in {node["id"] for node in nodes}:
            nodes, edges, chunks, sections = self._expand_anchor_context(answer_plan.primary_anchor_id, nodes, edges, chunks, sections)
        nodes, edges, chunks, sections = self._focus_context_for_plan(answer_plan, nodes, edges, chunks, sections, scope)
        bundle = self._build_evidence_bundle(question, answer_plan, hits, nodes, edges, chunks, sections)
        sources = self._compact_sources(bundle.sections, bundle.nodes, bundle.edges, bundle.chunks)
        rendered = self._render(question, bundle.nodes, bundle.edges, bundle.sections, bundle.chunks, answer_plan, scope, hops)
        debug_payload = {
            "raw_hits": raw_hits,
            "hits": hits,
            "answer_plan": answer_plan.to_dict(),
            "evidence_bundle": bundle.to_dict(),
            "scope": scope,
            "hops": hops,
            "nodes": bundle.nodes,
            "edges": bundle.edges,
            "sections": bundle.sections,
            "chunks": bundle.chunks,
        }
        return QueryResult(query=question, rendered=rendered, sources=sources, debug=debug_payload if debug else None)

    def _collapse_same_as_hits(self, question: str, hits: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        component_by_node: dict[str, frozenset[str]] = {}
        groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        for hit in hits:
            node_id = _hit_anchor_node_id(hit)
            if node_id:
                component = component_by_node.get(node_id)
                if component is None:
                    component = frozenset(self._same_as_component(node_id))
                    for member_id in component:
                        component_by_node[member_id] = component
                metadata = _hit_metadata(hit)
                view = str(metadata.get("view") or "") if hit.get("object_type") == "view_query" else ""
                groups[("same_as", "|".join(sorted(component)), view)].append(hit)
            else:
                groups[(hit["object_type"], hit["object_id"], "")].append(hit)
        collapsed = [self._best_hit_for_question(question, group) for group in groups.values()]
        collapsed.sort(
            key=lambda hit: (
                "_lexical_score" in hit,
                -_retrieval_ranking_score(question, hit, self.store.get_node(_hit_anchor_node_id(hit) or hit.get("object_id", ""))),
                hit.get("object_type", ""),
                hit.get("object_id", ""),
            )
        )
        return collapsed[:top_k]

    def _same_as_component(self, node_id: str) -> set[str]:
        component = {node_id}
        frontier = [node_id]
        while frontier:
            current = frontier.pop()
            for edge in self.store.adjacent_edges([current]):
                if edge["edge_type"] != "same_as":
                    continue
                other = edge["target_id"] if edge["source_id"] == current else edge["source_id"]
                if other.startswith("node::") and other not in component:
                    component.add(other)
                    frontier.append(other)
        return component

    def _best_hit_for_question(self, question: str, hits: list[dict[str, Any]]) -> dict[str, Any]:
        def score(hit: dict[str, Any]) -> float:
            node_id = _hit_anchor_node_id(hit)
            node = self.store.get_node(node_id) if node_id else None
            return _retrieval_ranking_score(question, hit, node)

        vector_hits = [hit for hit in hits if "_lexical_score" not in hit]
        return max(vector_hits or hits, key=score)

    def _lexical_hits(self, question: str, top_k: int) -> list[dict[str, Any]]:
        terms = _query_terms(question)
        if not terms:
            return []
        records = self.store.embedding_records()
        scored: list[dict[str, Any]] = []
        for record in records:
            text = _compact_text(record["text"])
            score = sum(len(_compact_text(term)) * text.count(_compact_text(term)) for term in terms)
            if score:
                scored.append({**record, "_lexical_score": score, "_distance": 1.0 / (score + 1)})
        scored.sort(key=lambda row: (-row["_lexical_score"], row["object_type"], row["object_id"]))
        return scored[:top_k]

    def _objects_from_hits(self, hits: list[dict[str, Any]]) -> tuple[set[str], set[str], set[str], set[str]]:
        node_ids: set[str] = set()
        edge_ids: set[str] = set()
        chunk_ids: set[str] = set()
        section_ids: set[str] = set()
        for hit in hits:
            object_type = hit["object_type"]
            object_id = hit["object_id"]
            if object_type == "node":
                node_ids.add(object_id)
                node = self.store.get_node(object_id)
                if node and node.get("chunk_id"):
                    chunk_ids.add(node["chunk_id"])
            elif object_type == "edge":
                edge_ids.add(object_id)
                edge = self.store.get_edge(object_id)
                if edge is not None:
                    if edge["source_id"].startswith("node::"):
                        node_ids.add(edge["source_id"])
                    if edge["target_id"].startswith("node::"):
                        node_ids.add(edge["target_id"])
            elif object_type == "chunk":
                chunk_ids.add(object_id)
                chunk = self.store.get_chunk(object_id)
                if chunk is not None:
                    section_ids.add(chunk["section_id"])
                    for node in self.store.list_nodes(section_id=chunk["section_id"]):
                        if node["chunk_id"] == object_id:
                            node_ids.add(node["id"])
            elif object_type == "section":
                section_ids.add(object_id)
                for node in self.store.list_nodes(section_id=object_id):
                    node_ids.add(node["id"])
            elif object_type == "view_query":
                metadata = _hit_metadata(hit)
                anchor_node_id = metadata.get("anchor_node_id")
                if isinstance(anchor_node_id, str):
                    node_ids.add(anchor_node_id)
                    node = self.store.get_node(anchor_node_id)
                    if node:
                        section_ids.add(node["section_id"])
                        if node.get("chunk_id"):
                            chunk_ids.add(node["chunk_id"])
                        if metadata.get("view") == "procedure":
                            for section_node in self.store.list_nodes(section_id=node["section_id"]):
                                node_ids.add(section_node["id"])
        return node_ids, edge_ids, chunk_ids, section_ids

    def _compact_sources(
        self,
        sections: list[dict[str, Any]],
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        chunks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        chunks_by_section: dict[str, set[str]] = defaultdict(set)
        for chunk in chunks:
            chunks_by_section[chunk["section_id"]].add(chunk["id"])
        for node in nodes:
            if node.get("chunk_id"):
                chunks_by_section[node["section_id"]].add(node["chunk_id"])
        for edge in edges:
            if edge.get("chunk_id"):
                chunks_by_section[edge["section_id"]].add(edge["chunk_id"])
        section_lookup = {section["id"]: section for section in sections}
        for section_id, chunk_ids in list(chunks_by_section.items()):
            if section_id not in section_lookup:
                section = self.store.get_section(section_id)
                if section:
                    section_lookup[section_id] = section
        sources = []
        for section_id in sorted(section_lookup, key=lambda sid: section_lookup[sid]["order_index"]):
            section = section_lookup[section_id]
            sources.append(
                {
                    "section_id": section_id,
                    "label": self._section_label(section),
                    "chunk_ids": sorted(chunks_by_section.get(section_id, set())),
                }
            )
        return sources

    def _build_evidence_bundle(
        self,
        question: str,
        answer_plan: AnswerPlan,
        hits: list[dict[str, Any]],
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        chunks: list[dict[str, Any]],
        sections: list[dict[str, Any]],
    ) -> EvidenceBundle:
        resolved = _facet_from_primary_view(answer_plan.primary_view)
        requested = self._requested_facet_for_plan(answer_plan, hits) or resolved
        fallback_reason = None if requested == resolved else f"{requested} unsupported for selected topic"
        topic_id, topic_label = self._topic_identity_for_plan(answer_plan, nodes, sections)
        return EvidenceBundle(
            query=question,
            topic_id=topic_id,
            topic_label=topic_label,
            facet=FacetPlan(requested=requested, resolved=resolved, fallback_reason=fallback_reason),
            sections=sections,
            chunks=chunks,
            nodes=nodes,
            edges=edges,
            primary_anchor_id=answer_plan.primary_anchor_id,
            primary_section_id=answer_plan.primary_section_id,
            diagnostics=[fallback_reason] if fallback_reason else [],
            discarded_topics=[],
        )

    def _requested_facet_for_plan(self, answer_plan: AnswerPlan, hits: list[dict[str, Any]]) -> Facet | None:
        if answer_plan.source != "topic_fallback":
            return None
        if answer_plan.primary_anchor_id is None:
            return None
        for hit in hits:
            if _hit_anchor_node_id(hit) != answer_plan.primary_anchor_id:
                continue
            facet = _facet_from_view_hint(_hit_metadata(hit).get("view"))
            if facet is not None:
                return facet
        return None

    def _topic_identity_for_plan(
        self,
        answer_plan: AnswerPlan,
        nodes: list[dict[str, Any]],
        sections: list[dict[str, Any]],
    ) -> tuple[str, str]:
        node_lookup = {node["id"]: node for node in nodes}
        if answer_plan.primary_anchor_id:
            node = node_lookup.get(answer_plan.primary_anchor_id) or self.store.get_node(answer_plan.primary_anchor_id)
            if node is not None:
                component = "|".join(sorted(self._same_as_component(node["id"])))
                return f"component::{component}", str(node["name"])
        if answer_plan.primary_section_id:
            section = next((section for section in sections if section["id"] == answer_plan.primary_section_id), None) or self.store.get_section(answer_plan.primary_section_id)
            if section is not None:
                return f"section::{answer_plan.primary_section_id}", self._section_label(section)
        if sections:
            section = sections[0]
            return f"section::{section['id']}", self._section_label(section)
        return "unknown", "Unknown topic"

    def _focus_context_for_plan(
        self,
        answer_plan: AnswerPlan,
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        chunks: list[dict[str, Any]],
        sections: list[dict[str, Any]],
        scope: EvidenceScope,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        if answer_plan.primary_view == "section_summary" and answer_plan.primary_section_id:
            section = self.store.get_section(answer_plan.primary_section_id)
            if section is None:
                return nodes, edges, chunks, sections
            chunk_ids = {chunk["id"] for chunk in self.store.list_chunks(section["standard_id"]) if chunk["section_id"] == section["id"]}
            focused_chunks = self.store.chunks_by_ids(chunk_ids)
            focused_nodes = [node for node in self.store.list_nodes(section["standard_id"]) if node["section_id"] == section["id"]]
            focused_edges = [edge for edge in self.store.list_edges(section["standard_id"]) if edge["section_id"] == section["id"]]
            return focused_nodes, focused_edges, focused_chunks, [section]
        if answer_plan.primary_view == "section_summary":
            return nodes, edges, chunks, sections
        if answer_plan.primary_view == "concept_definition" and scope == "full" and answer_plan.primary_anchor_id:
            expanded = self._expand_definition_component_context(answer_plan.primary_anchor_id)
            if expanded is not None:
                return expanded
        if answer_plan.primary_view == "procedure" and scope == "full":
            return nodes, edges, chunks, sections
        primary_section_id = answer_plan.primary_section_id
        if primary_section_id is None and answer_plan.primary_anchor_id:
            anchor = self.store.get_node(answer_plan.primary_anchor_id)
            primary_section_id = anchor["section_id"] if anchor is not None else None
        if primary_section_id is None:
            return nodes, edges, chunks, sections
        focused_nodes = [node for node in nodes if node["section_id"] == primary_section_id]
        focused_node_ids = {node["id"] for node in focused_nodes}
        focused_edges = [edge for edge in edges if edge["section_id"] == primary_section_id]
        for edge in focused_edges:
            for endpoint_id in [edge["source_id"], edge["target_id"]]:
                if endpoint_id.startswith("node::"):
                    focused_node_ids.add(endpoint_id)
        if focused_node_ids != {node["id"] for node in focused_nodes}:
            node_lookup = {node["id"]: node for node in focused_nodes}
            node_lookup.update({node["id"]: node for node in self.store.nodes_by_ids(focused_node_ids - set(node_lookup))})
            focused_nodes = list(node_lookup.values())
        focused_chunk_ids = {chunk["id"] for chunk in chunks if chunk["section_id"] == primary_section_id}
        focused_chunk_ids |= {node["chunk_id"] for node in focused_nodes if node.get("chunk_id")}
        focused_chunk_ids |= {edge["chunk_id"] for edge in focused_edges if edge.get("chunk_id")}
        focused_chunks = self.store.chunks_by_ids(focused_chunk_ids)
        focused_sections = [section for section in sections if section["id"] == primary_section_id]
        if not focused_sections:
            section = self.store.get_section(primary_section_id)
            focused_sections = [section] if section else []
        return focused_nodes, focused_edges, focused_chunks, focused_sections

    def _expand_definition_component_context(
        self,
        anchor_id: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]] | None:
        anchor = self.store.get_node(anchor_id)
        if anchor is None or anchor["type"] != "concept":
            return None
        component_ids = self._same_as_component(anchor_id)
        component_nodes = self.store.nodes_by_ids(component_ids)
        if not component_nodes:
            return None
        component_node_ids = {node["id"] for node in component_nodes}
        same_as_edges = [
            edge
            for edge in self.store.list_edges(standard_id=anchor["standard_id"])
            if edge["edge_type"] == "same_as"
            and edge["source_id"] in component_node_ids
            and edge["target_id"] in component_node_ids
        ]
        chunk_ids = {node["chunk_id"] for node in component_nodes if node.get("chunk_id")}
        chunk_ids |= {edge["chunk_id"] for edge in same_as_edges if edge.get("chunk_id")}
        component_chunks = self.store.chunks_by_ids(chunk_ids)
        section_ids = {node["section_id"] for node in component_nodes}
        section_ids |= {edge["section_id"] for edge in same_as_edges}
        component_sections = [section for section in self.store.list_sections(anchor["standard_id"]) if section["id"] in section_ids]
        return component_nodes, same_as_edges, component_chunks, component_sections

    def _expand_anchor_context(
        self,
        anchor_id: str,
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        chunks: list[dict[str, Any]],
        sections: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        node_ids = {node["id"] for node in nodes}
        edge_ids = {edge["id"] for edge in edges}
        chunk_ids = {chunk["id"] for chunk in chunks}
        section_ids = {section["id"] for section in sections}
        anchor = self.store.get_node(anchor_id)
        if anchor is None:
            return nodes, edges, chunks, sections
        node_ids.add(anchor_id)
        section_ids.add(anchor["section_id"])
        if anchor.get("chunk_id"):
            chunk_ids.add(anchor["chunk_id"])
        for edge in self.store.adjacent_edges([anchor_id]):
            if edge["edge_type"] == "same_as":
                continue
            edge_ids.add(edge["id"])
            if edge["source_id"].startswith("node::"):
                node_ids.add(edge["source_id"])
            if edge["target_id"].startswith("node::"):
                node_ids.add(edge["target_id"])
            section_ids.add(edge["section_id"])
            if edge.get("chunk_id"):
                chunk_ids.add(edge["chunk_id"])
        expanded_nodes = self.store.nodes_by_ids(node_ids)
        expanded_edges = [edge for edge in self.store.list_edges() if edge["id"] in edge_ids]
        expanded_chunks = self.store.chunks_by_ids(chunk_ids | {node["chunk_id"] for node in expanded_nodes if node.get("chunk_id")})
        for node in expanded_nodes:
            section_ids.add(node["section_id"])
        expanded_sections = [section for section in self.store.list_sections() if section["id"] in section_ids]
        return expanded_nodes, expanded_edges, expanded_chunks, expanded_sections

    def _expand_global_procedure_context(
        self,
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        chunks: list[dict[str, Any]],
        sections: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        standard_ids = {node["standard_id"] for node in nodes}
        standard_ids |= {edge["standard_id"] for edge in edges}
        standard_ids |= {chunk["standard_id"] for chunk in chunks}
        standard_ids |= {section["standard_id"] for section in sections}
        if not standard_ids:
            standard_ids = {standard["id"] for standard in self.store.list_standards()}
        global_edges = [
            edge
            for standard_id in standard_ids
            for edge in self.store.list_edges(standard_id=standard_id)
            if edge.get("extra", {}).get("scope") == "global"
            and edge.get("extra", {}).get("view") == "procedure"
            and edge["edge_type"] in {"precedes", "uses", "produces", "requires"}
        ]
        if not global_edges:
            return nodes, edges, chunks, sections
        node_ids = {node["id"] for node in nodes}
        for edge in global_edges:
            if edge["source_id"].startswith("node::"):
                node_ids.add(edge["source_id"])
            if edge["target_id"].startswith("node::"):
                node_ids.add(edge["target_id"])
        expanded_nodes = self.store.nodes_by_ids(node_ids)
        chunk_ids = {chunk["id"] for chunk in chunks}
        chunk_ids |= {node["chunk_id"] for node in expanded_nodes if node.get("chunk_id")}
        chunk_ids |= {edge["chunk_id"] for edge in global_edges if edge.get("chunk_id")}
        expanded_chunks = self.store.chunks_by_ids(chunk_ids)
        section_ids = {section["id"] for section in sections}
        section_ids |= {node["section_id"] for node in expanded_nodes}
        section_ids |= {edge["section_id"] for edge in global_edges}
        expanded_sections = [section for section in self.store.list_sections() if section["id"] in section_ids]
        edge_lookup = {edge["id"]: edge for edge in [*edges, *global_edges]}
        return expanded_nodes, list(edge_lookup.values()), expanded_chunks, expanded_sections

    def _plan_answer(self, question: str, hits: list[dict[str, Any]], nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> AnswerPlan:
        topic_groups = self._topic_hit_groups(hits)
        for topic_hits in topic_groups:
            for hit in topic_hits:
                plan = self._plan_from_surface_hit(hit, nodes, edges)
                if plan is not None:
                    expanded = self._glossary_expand_plan(question, plan)
                    return expanded
            same_section_plan = self._plan_from_same_section_support(topic_hits, hits, nodes, edges)
            if same_section_plan is not None:
                return self._glossary_expand_plan(question, same_section_plan)
            fallback = self._fallback_plan_for_topic(topic_hits, nodes)
            if fallback is not None:
                return self._glossary_expand_plan(question, fallback)
        for node in nodes:
            if node["type"] == "operation":
                return self._glossary_expand_plan(question, AnswerPlan("procedure", node["id"], node["section_id"], "fallback"))
        for node in nodes:
            if node["type"] in {"concept", "artifact"}:
                return self._glossary_expand_plan(question, AnswerPlan("concept_definition", node["id"], node["section_id"], "fallback"))
        return self._glossary_expand_plan(question, AnswerPlan("section_summary", source="fallback"))

    def _topic_hit_groups(self, hits: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
        groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for hit in hits:
            groups.setdefault(self._topic_key_for_hit(hit), []).append(hit)
        ordered_groups = list(groups.values())
        ordered_groups.sort(key=lambda group: min(hits.index(hit) for hit in group))
        return ordered_groups

    def _topic_key_for_hit(self, hit: dict[str, Any]) -> tuple[str, str]:
        node_id = _hit_anchor_node_id(hit)
        if node_id:
            return ("component", "|".join(sorted(self._same_as_component(node_id))))
        if hit["object_type"] == "edge":
            edge = self.store.get_edge(hit["object_id"])
            if edge is not None:
                if _is_condition_edge(edge):
                    return ("edge", edge["id"])
                for endpoint_id in [edge["source_id"], edge["target_id"]]:
                    if endpoint_id.startswith("node::"):
                        return ("component", "|".join(sorted(self._same_as_component(endpoint_id))))
        if hit["object_type"] == "chunk":
            chunk = self.store.get_chunk(hit["object_id"])
            if chunk is not None:
                return ("section", chunk["section_id"])
        section_id = hit.get("section_id")
        if isinstance(section_id, str):
            return ("section", section_id)
        return (hit["object_type"], hit["object_id"])

    def _plan_from_same_section_support(
        self,
        topic_hits: list[dict[str, Any]],
        hits: list[dict[str, Any]],
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
    ) -> AnswerPlan | None:
        section_ids = {section_id for hit in topic_hits if isinstance(section_id := hit.get("section_id"), str)}
        if not section_ids:
            return None
        topic_keys = {self._topic_key_for_hit(hit) for hit in topic_hits}
        for hit in hits:
            if hit in topic_hits or self._topic_key_for_hit(hit) in topic_keys:
                continue
            if hit.get("section_id") not in section_ids:
                continue
            plan = self._plan_from_surface_hit(hit, nodes, edges)
            if plan is not None:
                return plan
        return None

    def _fallback_plan_for_topic(self, topic_hits: list[dict[str, Any]], nodes: list[dict[str, Any]]) -> AnswerPlan | None:
        node_lookup = {node["id"]: node for node in nodes}
        for hit in topic_hits:
            anchor_node_id = _hit_anchor_node_id(hit)
            if anchor_node_id is None and hit["object_type"] == "node":
                anchor_node_id = hit["object_id"]
            node = node_lookup.get(anchor_node_id or "") or self.store.get_node(anchor_node_id or "")
            if node is None:
                continue
            if node["type"] == "operation":
                return AnswerPlan("procedure", node["id"], node["section_id"], "topic_fallback")
            if node["type"] in {"concept", "artifact"}:
                return AnswerPlan("concept_definition", node["id"], node["section_id"], "topic_fallback")
        return None

    def _glossary_expand_plan(self, question: str, plan: AnswerPlan) -> AnswerPlan:
        del question
        if plan.primary_view != "concept_definition" or not plan.primary_anchor_id:
            return plan
        anchor = self.store.get_node(plan.primary_anchor_id)
        if anchor is None or anchor["type"] != "concept":
            return plan
        primary_section_id = plan.primary_section_id or anchor["section_id"]
        primary_chunk = self.store.get_chunk(anchor.get("chunk_id") or "")
        if primary_chunk is None:
            return plan
        primary_text = str(primary_chunk.get("text") or "")
        section = self.store.get_section(primary_section_id)
        root = _section_root(str(section.get("number") or "")) if section else ""
        is_annex_like = bool(root) and root.isalpha() and len(root) <= 2
        is_short = len(primary_text) < 600
        if not (is_annex_like and is_short):
            return plan
        candidates = self._explanatory_sections_for_anchor(anchor, primary_section_id)
        if not candidates:
            return plan
        return AnswerPlan("section_summary", primary_section_id=candidates[0], source="glossary_expansion")

    def _explanatory_sections_for_anchor(self, anchor: dict[str, Any], exclude_section_id: str) -> list[str]:
        tokens = [str(anchor.get("name") or ""), *[str(value) for value in (anchor.get("keywords") or [])]]
        compact_tokens = {_compact_text(token) for token in tokens if len(_compact_text(token)) >= 3}
        if not compact_tokens:
            return []
        scored: list[tuple[int, int, str]] = []
        for chunk in self.store.list_chunks(anchor["standard_id"]):
            if chunk["section_id"] == exclude_section_id:
                continue
            compact_text = _compact_text(str(chunk.get("text") or ""))
            matches = max((compact_text.count(token) for token in compact_tokens), default=0)
            if not matches:
                continue
            length = len(str(chunk.get("text") or ""))
            if length < 120:
                continue
            scored.append((matches, length, chunk["section_id"]))
        scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
        section_ids = [section_id for _, _, section_id in scored]
        return list(dict.fromkeys(section_ids))



    def _plan_from_surface_hit(self, hit: dict[str, Any], nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> AnswerPlan | None:
        object_type = hit["object_type"]
        if object_type == "view_query":
            return self._plan_from_view_query_hit(hit)
        if object_type == "node":
            node = next((node for node in nodes if node["id"] == hit["object_id"]), None) or self.store.get_node(hit["object_id"])
            if node is None:
                return None
            if node["type"] == "operation":
                return AnswerPlan("procedure", node["id"], node["section_id"], "node")
            return AnswerPlan("concept_definition", node["id"], node["section_id"], "node")
        if object_type == "edge":
            edge = next((edge for edge in edges if edge["id"] == hit["object_id"]), None) or self.store.get_edge(hit["object_id"])
            if edge is not None and _is_condition_edge(edge):
                anchor_id = edge["source_id"] if edge["source_id"].startswith("node::") else edge["target_id"]
                return AnswerPlan("condition", anchor_id, edge["section_id"], "edge")
        return None

    def _plan_from_view_query_hit(self, hit: dict[str, Any]) -> AnswerPlan | None:
        metadata = _hit_metadata(hit)
        view = metadata.get("view")
        anchor_node_id = metadata.get("anchor_node_id")
        if not isinstance(anchor_node_id, str):
            return None
        section_id = hit.get("section_id")
        primary_section_id = section_id if isinstance(section_id, str) else None
        if view == "condition":
            if not self._node_has_condition_support(anchor_node_id):
                return None
            return AnswerPlan("condition", anchor_node_id, primary_section_id, "view_query")
        if view == "procedure":
            operation = self._procedure_anchor_for_surface(anchor_node_id)
            if operation is None:
                return None
            return AnswerPlan("procedure", operation["id"], operation["section_id"], "view_query")
        if view == "concept_definition":
            return AnswerPlan("concept_definition", anchor_node_id, primary_section_id, "view_query")
        return None

    def _procedure_anchor_for_surface(self, anchor_node_id: str) -> dict[str, Any] | None:
        anchor = self.store.get_node(anchor_node_id)
        if anchor is None:
            return None
        if anchor["type"] == "operation":
            return anchor
        connected_operations = []
        for edge in self.store.adjacent_edges([anchor_node_id]):
            if edge["edge_type"] == "same_as":
                continue
            other_id = edge["target_id"] if edge["source_id"] == anchor_node_id else edge["source_id"]
            other = self.store.get_node(other_id) if other_id.startswith("node::") else None
            if other is not None and other["type"] == "operation":
                connected_operations.append(other)
        connected_operations.sort(key=lambda node: (node["section_id"], node["name"], node["id"]))
        return connected_operations[0] if connected_operations else None

    def _node_has_condition_support(self, node_id: str) -> bool:
        return any(_is_condition_edge(edge) for edge in self.store.adjacent_edges([node_id]))

    def _render(
        self,
        question: str,
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        sections: list[dict[str, Any]],
        chunks: list[dict[str, Any]],
        answer_plan: AnswerPlan,
        scope: EvidenceScope,
        hops: int,
    ) -> str:
        if not nodes and not sections and chunks:
            sections = [section for section in self.store.list_sections() if section["id"] in {chunk["section_id"] for chunk in chunks}]
        operations = [node for node in nodes if node["type"] == "operation"]
        if answer_plan.primary_view == "concept_definition":
            return self._render_concept_definition_cards(answer_plan.primary_anchor_id, nodes, edges, chunks)
        if answer_plan.primary_view == "condition":
            return self._render_condition_cards(answer_plan.primary_anchor_id, nodes, edges, chunks)
        if answer_plan.primary_view == "procedure" and operations:
            focused_operations, focused_edges, focused_nodes, focused_chunks = self._focused_operation_subgraph(
                question,
                operations,
                nodes,
                edges,
                chunks,
                answer_plan.primary_anchor_id,
                answer_plan.primary_section_id,
                scope,
                hops,
            )
            return self._render_operation_cards(focused_operations, focused_nodes, focused_edges, focused_chunks)
        return self._render_section_cards(question, nodes, edges, sections, chunks)

    def _focused_operation_subgraph(
        self,
        question: str,
        operations: list[dict[str, Any]],
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        chunks: list[dict[str, Any]],
        primary_anchor_id: str | None = None,
        primary_section_id: str | None = None,
        scope: EvidenceScope = "local",
        hops: int = 3,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        operation_lookup = {operation["id"]: operation for operation in operations}
        node_lookup = {node["id"]: node for node in nodes}
        terms = _query_terms(question)
        scored = sorted(
            ((self._operation_score(operation, edges, node_lookup, terms), operation) for operation in operations),
            key=lambda item: (-item[0], item[1]["section_id"], item[1]["name"]),
        )
        positive = [(score, operation) for score, operation in scored if score > 0]
        selected_ids: set[str] = set()
        if primary_anchor_id is not None and primary_anchor_id in operation_lookup:
            selected_ids.add(primary_anchor_id)
        elif positive:
            max_score_by_section: dict[str, float] = {}
            for score, operation in positive:
                max_score_by_section[operation["section_id"]] = max(max_score_by_section.get(operation["section_id"], 0.0), score)
            best_score = positive[0][0]
            selected_sections = {
                section_id
                for section_id, score in max_score_by_section.items()
                if score >= max(1.0, best_score * 0.35)
            }
            for score, operation in positive:
                section_best = max_score_by_section[operation["section_id"]]
                if operation["section_id"] in selected_sections and score >= max(1.0, section_best * 0.35):
                    selected_ids.add(operation["id"])
        else:
            selected_ids = {operation["id"] for operation in operations[: min(4, len(operations))]}

        node_by_id = {node["id"]: node for node in nodes}
        edge_by_id = {edge["id"]: edge for edge in edges}
        anchor_section_id = primary_section_id
        if anchor_section_id is None and primary_anchor_id and primary_anchor_id in node_by_id:
            anchor_section_id = node_by_id[primary_anchor_id]["section_id"]
        if anchor_section_id is None and selected_ids:
            first_selected = node_by_id.get(next(iter(selected_ids)))
            anchor_section_id = first_selected["section_id"] if first_selected else None
        if scope == "local" and anchor_section_id is not None:
            selected_ids = {node_id for node_id in selected_ids if node_by_id.get(node_id, {}).get("section_id") == anchor_section_id}

        frontier = set(selected_ids)
        for _ in range(hops):
            adjacent_precedes = [edge for edge in self.store.adjacent_edges(frontier) if edge["edge_type"] == "precedes"]
            next_frontier: set[str] = set()
            for edge in adjacent_precedes:
                endpoint_nodes: list[dict[str, Any]] = []
                for endpoint_id in [edge["source_id"], edge["target_id"]]:
                    if not endpoint_id.startswith("node::"):
                        continue
                    node = node_by_id.get(endpoint_id) or self.store.get_node(endpoint_id)
                    if node is None or node["type"] != "operation":
                        continue
                    if scope == "local" and anchor_section_id is not None and node["section_id"] != anchor_section_id:
                        continue
                    node_by_id.setdefault(endpoint_id, node)
                    endpoint_nodes.append(node)
                if len(endpoint_nodes) != 2:
                    continue
                edge_by_id.setdefault(edge["id"], edge)
                for node in endpoint_nodes:
                    if node["id"] not in selected_ids:
                        selected_ids.add(node["id"])
                        next_frontier.add(node["id"])
            frontier = next_frontier
            if not frontier:
                break
        nodes = list(node_by_id.values())
        edges = list(edge_by_id.values())
        operations = [node for node in nodes if node["type"] == "operation"]

        focused_operations = [operation for operation in operations if operation["id"] in selected_ids]
        focused_operation_ids = {operation["id"] for operation in focused_operations}
        focused_node_ids = set(focused_operation_ids)
        focused_edge_ids: set[str] = set()
        for edge in edges:
            source_focused = edge["source_id"] in focused_operation_ids
            target_focused = edge["target_id"] in focused_operation_ids
            if edge["edge_type"] == "precedes":
                include_edge = source_focused and target_focused
            else:
                include_edge = source_focused or target_focused
            if not include_edge:
                continue
            focused_edge_ids.add(edge["id"])
            if edge["source_id"].startswith("node::"):
                focused_node_ids.add(edge["source_id"])
            if edge["target_id"].startswith("node::"):
                focused_node_ids.add(edge["target_id"])
        focused_edges = [edge for edge in edges if edge["id"] in focused_edge_ids]
        focused_nodes = [node for node in nodes if node["id"] in focused_node_ids]
        focused_chunk_ids: set[str] = set()
        for node in focused_nodes:
            chunk_id = node.get("chunk_id")
            if isinstance(chunk_id, str):
                focused_chunk_ids.add(chunk_id)
        for edge in focused_edges:
            chunk_id = edge.get("chunk_id")
            if isinstance(chunk_id, str):
                focused_chunk_ids.add(chunk_id)
        focused_chunk_lookup = {chunk["id"]: chunk for chunk in chunks if chunk["id"] in focused_chunk_ids}
        missing_chunk_ids = focused_chunk_ids - set(focused_chunk_lookup)
        if missing_chunk_ids:
            focused_chunk_lookup.update({chunk["id"]: chunk for chunk in self.store.chunks_by_ids(missing_chunk_ids)})
        focused_chunks = list(focused_chunk_lookup.values())
        return focused_operations, focused_edges, focused_nodes, focused_chunks

    def _operation_score(
        self,
        operation: dict[str, Any],
        edges: list[dict[str, Any]],
        node_lookup: dict[str, dict[str, Any]],
        terms: list[str],
    ) -> float:
        haystack = self._operation_haystack(operation, edges, node_lookup)
        return sum(len(term) * haystack.count(term) for term in terms)

    def _operation_haystack(
        self,
        operation: dict[str, Any],
        edges: list[dict[str, Any]],
        node_lookup: dict[str, dict[str, Any]],
    ) -> str:
        section = self.store.get_section(operation["section_id"])
        text_parts = [
            operation.get("name", ""),
            operation.get("description", ""),
            operation.get("evidence", ""),
            " ".join(operation.get("keywords", [])),
            json.dumps(operation.get("extra", {}), ensure_ascii=False),
        ]
        if section:
            text_parts.extend([section.get("number", ""), section.get("title", "")])
        for edge in edges:
            if edge["source_id"] != operation["id"] and edge["target_id"] != operation["id"]:
                continue
            text_parts.extend([edge.get("label", ""), edge.get("description", ""), edge.get("evidence", "")])
            other_id = edge["target_id"] if edge["source_id"] == operation["id"] else edge["source_id"]
            other = node_lookup.get(other_id)
            if other:
                text_parts.extend([other.get("name", ""), other.get("description", "")])
        return " ".join(text_parts).lower()

    def _render_concept_definition_cards(
        self,
        primary_anchor_id: str | None,
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        chunks: list[dict[str, Any]],
    ) -> str:
        node_lookup = {node["id"]: node for node in nodes}
        chunk_lookup = {chunk["id"]: chunk for chunk in chunks}
        concepts = [node for node in nodes if node["type"] == "concept"]
        if primary_anchor_id and primary_anchor_id in node_lookup and node_lookup[primary_anchor_id]["type"] != "concept":
            return self._render_node_definition_card(node_lookup[primary_anchor_id], nodes, edges, chunks)
        if primary_anchor_id and primary_anchor_id in node_lookup and node_lookup[primary_anchor_id]["type"] == "concept":
            component_ids = self._same_as_component(primary_anchor_id)
            component_concepts = [node for node in concepts if node["id"] in component_ids]
            concepts = sorted(component_concepts or [node_lookup[primary_anchor_id]], key=lambda node: self._node_document_order(node))
        if not concepts:
            return self._render_section_cards("", nodes, edges, [], chunks)
        lines: list[str] = ["# Concept from source text"]
        rendered_concept_ids: set[str] = set()
        for concept in concepts[:3]:
            rendered_concept_ids.add(concept["id"])
            section = self.store.get_section(concept["section_id"])
            concept_edges = [edge for edge in edges if edge["source_id"] == concept["id"] or edge["target_id"] == concept["id"]]
            lines.append("")
            lines.append(f"## {concept['name']}")
            if section:
                lines.append("")
                lines.append(f"Source: {self._section_label(section)}")
            source_excerpt = _source_excerpt_for_object(concept, concept_edges, chunk_lookup, 420)
            if source_excerpt:
                _append_source_text(lines, source_excerpt)
            note_lines = []
            if concept.get("description"):
                note_lines.append(concept["description"])
            if note_lines:
                lines.append("")
                lines.append("Notes:")
                for line in note_lines:
                    lines.append(f"- {line}")
            related_operations = self._related_operations_for_concept(concept, nodes, edges)
            if related_operations:
                lines.append("")
                lines.append("Related operations:")
                for operation in related_operations[:6]:
                    summary = operation.get("description") or operation["name"]
                    lines.append(f"- {operation['name']}: {_short_excerpt(summary, 220)}")
        remaining = [node for node in nodes if node["type"] == "concept" and node["id"] not in rendered_concept_ids]
        if remaining:
            lines.append("")
            lines.append("Related concepts:")
            for concept in remaining[:6]:
                lines.append(f"- {_node_compact_label(concept)}")
        return "\n".join(lines)

    def _render_node_definition_card(
        self,
        anchor: dict[str, Any],
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        chunks: list[dict[str, Any]],
    ) -> str:
        chunk_lookup = {chunk["id"]: chunk for chunk in chunks}
        section = self.store.get_section(anchor["section_id"])
        anchor_edges = [edge for edge in edges if edge["source_id"] == anchor["id"] or edge["target_id"] == anchor["id"]]
        lines = ["# Definition from source text", "", f"## {anchor['name']}"]
        if section:
            lines.extend(["", f"Source: {self._section_label(section)}"])
        source_excerpt = _source_excerpt_for_object(anchor, anchor_edges, chunk_lookup, 420)
        if source_excerpt:
            _append_source_text(lines, source_excerpt)
        note_lines = []
        if anchor.get("description"):
            note_lines.append(anchor["description"])
        if note_lines:
            lines.extend(["", "Notes:"])
            lines.extend(f"- {line}" for line in note_lines)
        related = [node for node in nodes if node["id"] != anchor["id"] and node["section_id"] == anchor["section_id"]]
        if related:
            lines.extend(["", "Related objects:"])
            lines.extend(f"- {_node_compact_label(node)}" for node in related[:6])
        return "\n".join(lines)

    def _related_operations_for_concept(
        self,
        concept: dict[str, Any],
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        adjacent_ids = {
            edge["source_id"] if edge["target_id"] == concept["id"] else edge["target_id"]
            for edge in edges
            if edge["source_id"] == concept["id"] or edge["target_id"] == concept["id"]
        }
        operations = [
            node
            for node in nodes
            if node["type"] == "operation" and (node["id"] in adjacent_ids or node["section_id"] == concept["section_id"])
        ]
        return self._ordered_operations(operations, edges)

    def _render_operation_cards(
        self,
        operations: list[dict[str, Any]],
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        chunks: list[dict[str, Any]],
    ) -> str:
        node_lookup = {node["id"]: node for node in nodes}
        chunk_lookup = {chunk["id"]: chunk for chunk in chunks}
        sections_in_order = []
        seen_sections: set[str] = set()
        for operation in self._ordered_operations(operations, edges):
            if operation["section_id"] not in seen_sections:
                seen_sections.add(operation["section_id"])
                sections_in_order.append(operation["section_id"])
        lines: list[str] = ["# Procedure from source text"]
        for section_id in sections_in_order:
            section_operations = [operation for operation in operations if operation["section_id"] == section_id]
            operation_order, side_operations = self._main_and_side_operations(section_operations, edges)
            section = self.store.get_section(section_id)
            lines.append("")
            lines.append(f"## {self._section_label(section)}")
            cluster_chunk_ids = []
            for operation in [*operation_order, *side_operations]:
                if operation.get("chunk_id"):
                    cluster_chunk_ids.append(operation["chunk_id"])
            for edge in edges:
                if edge["section_id"] == section_id and edge.get("chunk_id"):
                    cluster_chunk_ids.append(edge["chunk_id"])
            for chunk_id in dict.fromkeys(cluster_chunk_ids):
                chunk = chunk_lookup.get(chunk_id)
                if chunk is not None:
                    source_text = _readable_source_text(chunk["text"])
                    if source_text:
                        _append_source_text(lines, source_text)
            if len(operation_order) > 1:
                lines.append("")
                lines.append("Procedure order:")
                for index, operation in enumerate(operation_order, start=1):
                    lines.append(f"{index}. {operation['name']}")
            for index, operation in enumerate(operation_order, start=1):
                lines.append("")
                lines.append(f"### Step {index}. {operation['name']}")
                note_lines = []
                if operation.get("description"):
                    note_lines.append(operation["description"])
                if note_lines:
                    lines.append("")
                    lines.append("Notes:")
                    for note in note_lines:
                        lines.append(f"- {note}")
                grouped = self._edge_groups(operation["id"], edges, node_lookup)
                for title, values in grouped:
                    if not values:
                        continue
                    lines.append("")
                    lines.append(f"{title}:")
                    for value in values:
                        lines.append(f"- {value}")
                linked_names = self._same_as_names(operation["id"], edges, node_lookup)
                if linked_names:
                    lines.append("")
                    lines.append("Same-as links:")
                    for name in linked_names:
                        lines.append(f"- {name}")
            if side_operations:
                lines.append("")
                lines.append("Related / conditional operations:")
                for operation in side_operations:
                    summary = operation.get("description") or operation.get("evidence") or operation["name"]
                    lines.append(f"- {operation['name']}: {_short_excerpt(summary, 220)}")
        return "\n".join(lines)

    def _render_global_procedure_flow(
        self,
        operations: list[dict[str, Any]],
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        chunks: list[dict[str, Any]],
    ) -> str:
        node_lookup = {node["id"]: node for node in nodes}
        chunk_lookup = {chunk["id"]: chunk for chunk in chunks}
        operation_ids = {operation["id"] for operation in operations}
        global_operation_ids = {
            node_id
            for edge in edges
            if edge["edge_type"] == "precedes"
            for node_id in (edge["source_id"], edge["target_id"])
            if node_id in operation_ids
        }
        if not global_operation_ids:
            return self._render_operation_cards(operations, nodes, edges, chunks)
        ordered_operations = self._ordered_operations([operation for operation in operations if operation["id"] in global_operation_ids], edges)
        lines: list[str] = ["# Global procedure from source text"]
        lines.extend(["", "## Procedure spine"])
        for index, operation in enumerate(ordered_operations, start=1):
            section = self.store.get_section(operation["section_id"])
            suffix = f" — {self._section_label(section)}" if section else ""
            lines.append(f"{index}. {operation['name']}{suffix}")
        lines.extend(["", "## Step details"])
        for index, operation in enumerate(ordered_operations, start=1):
            lines.extend(["", f"### Step {index}. {operation['name']}"])
            section = self.store.get_section(operation["section_id"])
            if section:
                lines.extend(["", f"Source: {self._section_label(section)}"])
            operation_edges = [edge for edge in edges if edge["source_id"] == operation["id"] or edge["target_id"] == operation["id"]]
            source_text = _source_excerpt_for_object(operation, operation_edges, chunk_lookup)
            if source_text:
                _append_source_text(lines, source_text)
            if operation.get("description"):
                lines.extend(["", "Notes:", f"- {operation['description']}"])
            incoming = [edge for edge in edges if edge["target_id"] == operation["id"] and edge["edge_type"] == "precedes"]
            outgoing = [edge for edge in edges if edge["source_id"] == operation["id"] and edge["edge_type"] == "precedes"]
            if incoming:
                lines.extend(["", "Comes after:"])
                for edge in incoming:
                    source = node_lookup.get(edge["source_id"])
                    lines.append(f"- {_node_compact_label(source) if source else edge['source_id']}")
            if outgoing:
                lines.extend(["", "Next steps:"])
                for edge in outgoing:
                    target = node_lookup.get(edge["target_id"])
                    lines.append(f"- {_node_compact_label(target) if target else edge['target_id']}")
            for title, values in self._edge_groups(operation["id"], edges, node_lookup):
                if values:
                    lines.extend(["", title + ":"])
                    lines.extend(f"- {value}" for value in values)
        lines.extend(["", "## Procedure relations:"])
        for edge in sorted(edges, key=lambda item: (item["edge_type"] != "precedes", item["source_id"], item["target_id"])):
            source = node_lookup.get(edge["source_id"])
            target = node_lookup.get(edge["target_id"])
            lines.append(
                f"- {edge['edge_type']}: {_node_compact_label(source) if source else edge['source_id']} -> {_node_compact_label(target) if target else edge['target_id']}"
            )
        return "\n".join(lines)

    def _render_condition_cards(
        self,
        primary_anchor_id: str | None,
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        chunks: list[dict[str, Any]],
    ) -> str:
        node_lookup = {node["id"]: node for node in nodes}
        chunk_lookup = {chunk["id"]: chunk for chunk in chunks}
        condition_edges = [edge for edge in edges if _is_condition_edge(edge)]
        if primary_anchor_id:
            anchored = [
                edge
                for edge in condition_edges
                if edge["source_id"] == primary_anchor_id or edge["target_id"] == primary_anchor_id
            ]
            if anchored:
                condition_edges = anchored
        if not condition_edges:
            return self._render_section_cards("", nodes, edges, [], chunks)

        lines: list[str] = ["# Conditions from source text"]
        for index, edge in enumerate(sorted(condition_edges, key=lambda item: (item["section_id"], item["edge_type"], item["id"])), start=1):
            source = node_lookup.get(edge["source_id"])
            target = node_lookup.get(edge["target_id"])
            section = self.store.get_section(edge["section_id"])
            lines.append("")
            lines.append(f"## Condition {index}: {edge['label'] or _label_key(edge['edge_type'])}")
            if section:
                lines.append("")
                lines.append(f"Source: {self._section_label(section)}")
            subject = _node_compact_label(source) if source else edge["source_id"]
            target_label = _node_compact_label(target) if target else edge["target_id"]
            source_excerpt = _source_excerpt_for_object(edge, [], chunk_lookup, 420)
            if source_excerpt:
                _append_source_text(lines, source_excerpt)
            lines.append("")
            lines.append(f"- Subject: {subject}")
            lines.append(f"- Related object: {target_label}")
            applicable_when = []
            required_conditions = []
            default_behavior = []
            rule_details = []
            if edge.get("condition_text"):
                if edge["edge_type"] == "requires":
                    required_conditions.append(edge["condition_text"])
                else:
                    applicable_when.append(edge["condition_text"])
            if edge.get("default_value"):
                default_behavior.append(edge["default_value"])
            if edge.get("description"):
                rule_details.append(edge["description"])
            if edge.get("label") and edge["label"] not in rule_details and edge["label"] != edge["edge_type"]:
                rule_details.append(edge["label"])
            if edge["edge_type"] == "requires" and not required_conditions:
                required_conditions.append(target_label)
            if edge["edge_type"] == "defaults_to" and not default_behavior:
                default_behavior.append(target_label)
            for title, values in [
                ("Applicable when", applicable_when),
                ("Required conditions", required_conditions),
                ("Default behavior", default_behavior),
                ("Rule details", rule_details),
            ]:
                unique_values = list(dict.fromkeys(value for value in values if value))
                if unique_values:
                    lines.append("")
                    lines.append(f"{title}:")
                    for value in unique_values:
                        lines.append(f"- {value}")
            related_operations = [node for node in [source, target] if node and node["type"] == "operation"]
            if related_operations:
                lines.append("")
                lines.append("Related steps:")
                for operation in related_operations:
                    summary = operation.get("description") or operation.get("evidence") or operation["name"]
                    lines.append(f"- {operation['name']}: {_short_excerpt(summary, 220)}")
        return "\n".join(lines)

    def _render_section_cards(
        self,
        question: str,
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        sections: list[dict[str, Any]],
        chunks: list[dict[str, Any]],
    ) -> str:
        if not sections:
            return f"No indexed evidence matched: {question}"
        nodes_by_section: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for node in nodes:
            nodes_by_section[node["section_id"]].append(node)
        chunks_by_section: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for chunk in chunks:
            chunks_by_section[chunk["section_id"]].append(chunk)
        cards: list[str] = []
        for section in sorted(sections, key=lambda item: item["order_index"]):
            lines = [f"## Source section: {self._section_label(section)}"]
            section_nodes = nodes_by_section.get(section["id"], [])
            section_edges = [edge for edge in edges if edge["section_id"] == section["id"]]
            chunk_evidence = [_readable_source_text(chunk["text"]) for chunk in chunks_by_section.get(section["id"], [])]
            if chunk_evidence:
                lines.append("")
                lines.append("Source text:")
                for item in chunk_evidence[:2]:
                    for source_line in item.splitlines():
                        lines.append(f"> {source_line}" if source_line else ">")
            if section_nodes:
                lines.append("")
                lines.append("Related objects:")
                for node in section_nodes:
                    lines.append(f"- {node['name']}")
                    if node.get("description"):
                        lines.append(f"  - {node['description']}")
            if section_edges:
                lines.append("")
                lines.append("Related relations:")
                for edge in section_edges:
                    lines.append(f"- {_label_key(edge['edge_type'])}: {edge['label'] or edge['description'] or edge['id']}")
            cards.append("\n".join(lines))
        return "\n\n".join(cards)


    def _main_and_side_operations(self, operations: list[dict[str, Any]], edges: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        operation_ids = {operation["id"] for operation in operations}
        precedes_edges = [edge for edge in edges if edge["edge_type"] == "precedes" and edge["source_id"] in operation_ids and edge["target_id"] in operation_ids]
        if not precedes_edges:
            return self._ordered_operations(operations, edges), []
        neighbors: dict[str, set[str]] = {operation_id: set() for operation_id in operation_ids}
        for edge in precedes_edges:
            neighbors[edge["source_id"]].add(edge["target_id"])
            neighbors[edge["target_id"]].add(edge["source_id"])
        components: list[set[str]] = []
        seen: set[str] = set()
        for operation_id in operation_ids:
            if operation_id in seen or not neighbors[operation_id]:
                continue
            stack = [operation_id]
            component: set[str] = set()
            seen.add(operation_id)
            while stack:
                current = stack.pop()
                component.add(current)
                for neighbor in neighbors[current]:
                    if neighbor not in seen:
                        seen.add(neighbor)
                        stack.append(neighbor)
            components.append(component)
        if not components:
            return self._ordered_operations(operations, edges), []
        main_ids = max(components, key=lambda component: (len(component), sorted(component)))
        main = [operation for operation in operations if operation["id"] in main_ids]
        side = [operation for operation in operations if operation["id"] not in main_ids]
        return self._ordered_operations(main, edges), sorted(side, key=lambda item: (item["section_id"], item["name"]))

    def _ordered_operations(self, operations: list[dict[str, Any]], edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
        operation_ids = {operation["id"] for operation in operations}
        lookup = {operation["id"]: operation for operation in operations}
        outgoing: dict[str, list[str]] = defaultdict(list)
        incoming_count = {operation_id: 0 for operation_id in operation_ids}
        for edge in edges:
            if edge["edge_type"] != "precedes":
                continue
            if edge["source_id"] in operation_ids and edge["target_id"] in operation_ids:
                outgoing[edge["source_id"]].append(edge["target_id"])
                incoming_count[edge["target_id"]] += 1
        def operation_order_key(operation_id: str) -> tuple[int, str, str]:
            operation = lookup[operation_id]
            section = self.store.get_section(operation["section_id"])
            return (section.get("order_index", 0) if section else 0, operation["section_id"], operation["name"])

        queue = sorted([operation_id for operation_id, count in incoming_count.items() if count == 0], key=operation_order_key)
        ordered_ids: list[str] = []
        while queue:
            current = queue.pop(0)
            ordered_ids.append(current)
            for target in sorted(outgoing[current], key=operation_order_key):
                incoming_count[target] -= 1
                if incoming_count[target] == 0:
                    queue.append(target)
            queue.sort(key=operation_order_key)
        for operation_id in sorted(operation_ids, key=operation_order_key):
            if operation_id not in ordered_ids:
                ordered_ids.append(operation_id)
        return [lookup[operation_id] for operation_id in ordered_ids]

    def _edge_groups(
        self,
        operation_id: str,
        edges: list[dict[str, Any]],
        node_lookup: dict[str, dict[str, Any]],
    ) -> list[tuple[str, list[str]]]:
        mapping = [
            ("uses", "使用"),
            ("produces", "产出"),
            ("applies_when", "适用条件"),
            ("requires", "需要"),
            ("defaults_to", "默认"),
            ("references", "参考"),
        ]
        groups = []
        for edge_type, title in mapping:
            values = []
            for edge in edges:
                if edge["edge_type"] != edge_type or edge["source_id"] != operation_id:
                    continue
                target = node_lookup.get(edge["target_id"])
                value = _node_compact_label(target) if target else edge["target_id"]
                detail_lines = [item for item in [edge["condition_text"], edge["default_value"]] if item]
                detail_lines = list(dict.fromkeys(detail_lines))
                if detail_lines:
                    values.append("\n".join([value, *[f"  - {line}" for line in detail_lines]]))
                else:
                    values.append(value)
            groups.append((title, values))
        return groups

    def _same_as_names(
        self,
        node_id: str,
        edges: list[dict[str, Any]],
        node_lookup: dict[str, dict[str, Any]],
    ) -> list[str]:
        names: list[str] = []
        for edge in edges:
            if edge["edge_type"] != "same_as":
                continue
            other_id = ""
            if edge["source_id"] == node_id:
                other_id = edge["target_id"]
            elif edge["target_id"] == node_id:
                other_id = edge["source_id"]
            if other_id and other_id in node_lookup:
                other = node_lookup[other_id]
                section = self.store.get_section(other["section_id"])
                suffix = f" ({self._section_label(section)})" if section else ""
                names.append(f"{other['name']}{suffix}")
        return sorted(set(names))

    def _evidence_lines(self, nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> list[str]:
        evidence = []
        for node in nodes:
            if node.get("evidence"):
                evidence.append(_short_excerpt(node["evidence"]))
        for edge in edges:
            if edge.get("evidence"):
                evidence.append(_short_excerpt(edge["evidence"]))
        return list(dict.fromkeys(evidence))

    def _node_document_order(self, node: dict[str, Any]) -> tuple[int, str, str]:
        section = self.store.get_section(node["section_id"])
        return (section.get("order_index", 0) if section else 0, node["section_id"], node["id"])

    def _section_label(self, section: dict[str, Any] | None) -> str:
        if section is None:
            return "Unknown section"
        standards = {standard["id"]: standard for standard in self.store.list_standards()}
        standard_title = standards.get(section["standard_id"], {}).get("title", section["standard_id"])
        match = re.search(r"JJF\s*\d+(?:\.\d+)?[-—]\d+", standard_title)
        prefix = match.group(0).replace("—", "-") if match else standard_title
        return f"{prefix} {section['number']}"


def _append_extra(lines: list[str], extra: dict[str, Any], title: str) -> None:
    extra_lines = _extra_lines(extra)
    if not extra_lines:
        return
    lines.append("")
    lines.append(f"{title}:")
    for line in extra_lines:
        lines.append(f"- {line}")


def _extra_lines(extra: dict[str, Any]) -> list[str]:
    return [f"{_label_key(key)}: {_format_extra(value)}" for key, value in extra.items() if value not in ("", [], {}, None)]


def _extra_inline(extra: dict[str, Any]) -> str:
    return "; ".join(_extra_lines(extra))


def _node_label(node: dict[str, Any] | None) -> str:
    if node is None:
        return ""
    parts = [f"{node['name']} ({node['type']})"]
    if node.get("description"):
        parts.append(node["description"])
    extra = _extra_inline(node.get("extra", {}))
    if extra:
        parts.append(extra)
    return ": ".join(parts)


def _node_compact_label(node: dict[str, Any] | None) -> str:
    if node is None:
        return ""
    return str(node["name"])


def _format_extra(value: Any) -> str:
    if isinstance(value, list):
        return "; ".join(_format_extra(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _label_key(key: str) -> str:
    return key.replace("_", " ")


CONDITION_EDGE_TYPES = {"applies_when", "requires", "defaults_to"}


def _section_root(number: str) -> str:
    return number.split(".", 1)[0].strip()


def _is_condition_edge(edge: dict[str, Any]) -> bool:
    return edge["edge_type"] in CONDITION_EDGE_TYPES or bool(edge.get("condition_text"))


def _join_nonempty(values: list[str]) -> str:
    return "; ".join(value for value in values if value)


def _hit_anchor_node_id(hit: dict[str, Any]) -> str | None:
    if hit.get("object_type") == "node" and isinstance(hit.get("object_id"), str):
        return hit["object_id"]
    metadata = _hit_metadata(hit)
    anchor_node_id = metadata.get("anchor_node_id")
    return anchor_node_id if isinstance(anchor_node_id, str) else None


def _retrieval_ranking_score(question: str, hit: dict[str, Any], node: dict[str, Any] | None) -> float:
    score = _query_specific_hit_score(question, hit, node)
    if hit.get("object_type") == "view_query":
        return score * 0.35
    return score


def _query_specific_hit_score(question: str, hit: dict[str, Any], node: dict[str, Any] | None) -> float:
    metadata = _hit_metadata(hit)
    name = node["name"] if node else str(metadata.get("anchor_node_name") or "")
    haystack = _compact_text(" ".join([name, str(hit.get("text", ""))]))
    compact_question = _compact_text(question)
    score = _hit_score(hit, 0)
    for term in _query_terms(question):
        compact_term = _compact_text(term)
        if compact_term and compact_term in haystack:
            score += min(len(compact_term), 12) * 2.0
    if any(term and _compact_text(name).endswith(_compact_text(term)) for term in _query_terms(question)):
        score += 4.0
    score -= min(len(_compact_text(name)), 80) / 1000.0
    return score


def _compact_text(text: str) -> str:
    return re.sub(r"\s+", "", text.lower())


def _facet_from_primary_view(view: str) -> Facet:
    if view == "procedure":
        return "procedure"
    if view == "condition":
        return "condition"
    if view == "concept_definition":
        return "definition"
    return "source"


def _facet_from_view_hint(view: Any) -> Facet | None:
    if view == "procedure":
        return "procedure"
    if view == "condition":
        return "condition"
    if view == "concept_definition":
        return "definition"
    return None


def _hit_metadata(hit: dict[str, Any]) -> dict[str, Any]:
    metadata = hit.get("metadata", {})
    if isinstance(metadata, str):
        try:
            loaded = json.loads(metadata)
        except json.JSONDecodeError:
            return {}
        return loaded if isinstance(loaded, dict) else {}
    return metadata if isinstance(metadata, dict) else {}


def _hit_score(hit: dict[str, Any], rank: int) -> float:
    if "_lexical_score" in hit:
        lexical_score = hit.get("_lexical_score", 0)
        return float(lexical_score) / 100.0 if isinstance(lexical_score, (int, float)) else 0.0
    distance = hit.get("_distance")
    if isinstance(distance, (int, float)) and distance >= 0:
        return 1.0 / max(float(distance), 0.001)
    return 1.0 / (rank + 1)


def _dedupe_hits(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    unique = []
    for hit in hits:
        key = (hit["object_type"], hit["object_id"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(hit)
    return unique


def _global_procedure_edges(edges: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        edge
        for edge in edges
        if edge.get("extra", {}).get("scope") == "global"
        and edge.get("extra", {}).get("view") == "procedure"
        and edge["edge_type"] in {"precedes", "uses", "produces", "requires"}
    ]


def _query_terms(question: str) -> list[str]:
    lowered = question.lower()
    ascii_terms = [term for term in re.findall(r"[a-z0-9_.-]+", lowered) if len(term) > 1]
    cjk_runs = re.findall(r"[\u4e00-\u9fff]+", lowered)
    cjk_terms: list[str] = []
    for run in cjk_runs:
        if len(run) >= 2:
            cjk_terms.append(run)
        for n in range(2, min(6, len(run)) + 1):
            cjk_terms.extend(run[i : i + n] for i in range(0, len(run) - n + 1))
    compact = re.sub(r"\s+", "", lowered)
    mixed_terms = re.findall(r"[a-z0-9_.-]+[\u4e00-\u9fff]+|[\u4e00-\u9fff]+[a-z0-9_.-]+", compact)
    terms = [term for term in [*ascii_terms, *mixed_terms, *cjk_terms] if term not in {"?", "？"}]
    return sorted(set(terms), key=lambda term: (-len(term), term))


def _append_source_text(lines: list[str], source_text: str) -> None:
    lines.append("")
    lines.append("Source text:")
    for source_line in source_text.splitlines():
        lines.append(f"> {source_line}" if source_line else ">")



def _source_excerpt_for_object(
    obj: dict[str, Any],
    edges: list[dict[str, Any]],
    chunk_lookup: dict[str, dict[str, Any]],
    limit: int = 420,
) -> str:
    del limit
    chunk_id = obj.get("chunk_id")
    chunk = chunk_lookup.get(chunk_id) if isinstance(chunk_id, str) else None
    if chunk is None:
        for edge in edges:
            edge_chunk_id = edge.get("chunk_id")
            if isinstance(edge_chunk_id, str) and edge_chunk_id in chunk_lookup:
                chunk = chunk_lookup[edge_chunk_id]
                break
    return _readable_source_text(str(chunk.get("text") or "")) if chunk is not None else ""


def _readable_source_text(chunk_text: str) -> str:
    lines = []
    for line in chunk_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[path]") or stripped.startswith("[title]") or stripped.startswith("[section]"):
            continue
        lines.append(line)
    return "\n".join(lines).strip()



def _short_excerpt(text: str, limit: int = 120) -> str:
    clean = " ".join(text.split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1].rstrip() + "..."
