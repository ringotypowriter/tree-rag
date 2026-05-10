from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from standardrag.cache import build_cache_key
from standardrag.db import SQLiteStore
from standardrag.ids import edge_id, text_hash
from standardrag.llm import LLMClient
from standardrag.prompts import PromptTemplate, default_prompt_dir, load_prompt
from standardrag.schemas import ProcedureStitchingExtraction

logger = logging.getLogger(__name__)

SOURCE_PASS = "procedure_stitching"
VIEW = "procedure"
SCOPE = "global"
PROCEDURE_EDGE_TYPES = {"precedes"}
ARTIFACT_EDGE_TYPES = {"uses", "produces", "requires"}


@dataclass(frozen=True)
class StitchingResult:
    edges: list[dict[str, Any]]
    diagnostics: list[dict[str, Any]]


class ProcedureStitcher:
    def __init__(self, store: SQLiteStore, llm: LLMClient, prompt: PromptTemplate | None = None):
        self.store = store
        self.llm = llm
        self.prompt = prompt or load_prompt(default_prompt_dir() / "procedure_stitching.md")

    def stitch(self, standard_id: str) -> StitchingResult:
        self.store.init_db()
        summary = self._graph_summary(standard_id)
        if not summary["operations"]:
            self.store.replace_global_edges(standard_id, [], SOURCE_PASS)
            self.store.replace_extraction_diagnostics(standard_id, SOURCE_PASS, self.prompt.version, [])
            return StitchingResult([], [])
        prompt = self.prompt.render(
            standard_id=standard_id,
            graph_summary_json=json.dumps(summary, ensure_ascii=False, indent=2),
        )
        cache_key = build_cache_key(
            prompt_version=self.prompt.version,
            standard_id=standard_id,
            section_id="",
            chunk_id=f"global::{standard_id}",
            chunk_text_hash=text_hash(json.dumps(summary, ensure_ascii=False, sort_keys=True)),
            phase=SOURCE_PASS,
            model=self.llm.model,
        )
        cached = self.store.get_cache(cache_key)
        if cached is not None:
            extraction = ProcedureStitchingExtraction.model_validate(cached)
            logger.info("procedure stitching cache hit standard_id=%s edges=%d diagnostics=%d", standard_id, len(extraction.edges), len(extraction.diagnostics))
        else:
            logger.info("procedure stitching llm request standard_id=%s operations=%d artifacts=%d", standard_id, len(summary["operations"]), len(summary["artifacts"]))
            extraction = ProcedureStitchingExtraction.model_validate(self.llm.complete_json(prompt))
            self.store.put_cache(cache_key, self.prompt.version, self.llm.model, {"prompt": prompt, "summary": summary}, extraction.model_dump())
        if extraction.standard_id != standard_id:
            raise ValueError(f"procedure stitching standard mismatch: expected {standard_id}, got {extraction.standard_id}")
        edges, diagnostics = self._validated_output(standard_id, extraction)
        self.store.replace_global_edges(standard_id, edges, SOURCE_PASS)
        self.store.replace_extraction_diagnostics(standard_id, SOURCE_PASS, self.prompt.version, diagnostics)
        return StitchingResult(edges, diagnostics)

    def _graph_summary(self, standard_id: str) -> dict[str, Any]:
        standard = next((item for item in self.store.list_standards() if item["id"] == standard_id), None)
        sections = self.store.list_sections(standard_id)
        nodes = self.store.list_nodes(standard_id=standard_id)
        edges = self.store.list_edges(standard_id=standard_id)
        node_summary = [_node_summary(node) for node in nodes if node["type"] in {"operation", "artifact"}]
        node_lookup = {node["id"]: node for node in nodes}
        return {
            "standard": standard or {"id": standard_id, "title": ""},
            "sections": [_section_summary(section) for section in sections],
            "operations": [node for node in node_summary if node["type"] == "operation"],
            "artifacts": [node for node in node_summary if node["type"] == "artifact"],
            "local_edges": [
                _edge_summary(edge, node_lookup)
                for edge in edges
                if edge["edge_type"] in {"precedes", "uses", "produces", "requires", "applies_when"}
                and edge.get("source") != "deterministic"
                and edge.get("extra", {}).get("scope") != SCOPE
            ],
        }

    def _validated_output(self, standard_id: str, extraction: ProcedureStitchingExtraction) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        nodes = {node["id"]: node for node in self.store.list_nodes(standard_id=standard_id)}
        existing_pairs = {
            (edge["source_id"], edge["target_id"], edge["edge_type"])
            for edge in self.store.list_edges(standard_id=standard_id)
            if edge.get("extra", {}).get("source_pass") != SOURCE_PASS
        }
        accepted: list[dict[str, Any]] = []
        diagnostics = [_normalized_diagnostic(diagnostic.model_dump()) for diagnostic in extraction.diagnostics]
        seen: set[tuple[str, str, str]] = set()
        precedes_edges: list[tuple[str, str]] = []
        for extracted in extraction.edges:
            source = nodes.get(extracted.source)
            target = nodes.get(extracted.target)
            if source is None or target is None:
                diagnostics.append(_diagnostic_for_missing_node(extracted.source, extracted.target, extracted.edge_type))
                continue
            if extracted.edge_type in PROCEDURE_EDGE_TYPES and (source["type"] != "operation" or target["type"] != "operation"):
                diagnostics.append(_diagnostic_for_conflict(source, target, extracted.edge_type, "precedes requires operation -> operation"))
                continue
            if extracted.edge_type in ARTIFACT_EDGE_TYPES and (source["type"] != "operation" or target["type"] != "artifact"):
                diagnostics.append(_diagnostic_for_conflict(source, target, extracted.edge_type, "artifact flow requires operation -> artifact"))
                continue
            pair = (extracted.source, extracted.target, extracted.edge_type)
            if pair in seen or pair in existing_pairs:
                continue
            seen.add(pair)
            extra = {**extracted.extra, "scope": SCOPE, "view": VIEW, "source_pass": SOURCE_PASS, "prompt_version": self.prompt.version}
            row = {
                "id": edge_id(f"global::{standard_id}", extracted.source, extracted.target, extracted.edge_type, extracted.label),
                "section_id": source["section_id"],
                "chunk_id": None,
                "source_id": extracted.source,
                "target_id": extracted.target,
                "edge_type": extracted.edge_type,
                "label": extracted.label,
                "description": extracted.description,
                "evidence": extracted.evidence,
                "condition_text": extracted.condition_text,
                "modality": extracted.modality,
                "default_value": extracted.default_value,
                "via_id": extracted.via or None,
                "extra": extra,
            }
            accepted.append(row)
            if extracted.edge_type == "precedes":
                precedes_edges.append((extracted.source, extracted.target))
        if _has_cycle(precedes_edges):
            diagnostics.append(
                {
                    "severity": "warning",
                    "code": "cycle_detected",
                    "section_id": "",
                    "message": "Global procedure precedes edges contain a cycle.",
                    "expected": {"edge_type": "precedes", "graph_shape": "acyclic procedure DAG"},
                    "attempted_relation": {},
                    "evidence": {},
                    "repair_hint": {"action": "review_global_precedes_edges", "target_pass": SOURCE_PASS},
                }
            )
            accepted = [edge for edge in accepted if edge["edge_type"] != "precedes"]
        return accepted, diagnostics


def _section_summary(section: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": section["id"],
        "parent_id": section.get("parent_id"),
        "number": section.get("number", ""),
        "title": section.get("title", ""),
        "order_index": section.get("order_index", 0),
        "excerpt": _short(section.get("text", ""), 360),
    }


def _node_summary(node: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": node["id"],
        "type": node["type"],
        "name": node["name"],
        "section_id": node["section_id"],
        "chunk_id": node.get("chunk_id"),
        "description": node.get("description", ""),
        "keywords": node.get("keywords", []),
        "extra": node.get("extra", {}),
        "evidence": _short(node.get("evidence", ""), 240),
    }


def _edge_summary(edge: dict[str, Any], node_lookup: dict[str, dict[str, Any]]) -> dict[str, Any]:
    source = node_lookup.get(edge["source_id"])
    target = node_lookup.get(edge["target_id"])
    return {
        "id": edge["id"],
        "source_id": edge["source_id"],
        "source_name": source["name"] if source else edge["source_id"],
        "target_id": edge["target_id"],
        "target_name": target["name"] if target else edge["target_id"],
        "edge_type": edge["edge_type"],
        "label": edge.get("label", ""),
        "description": edge.get("description", ""),
        "condition_text": edge.get("condition_text", ""),
        "evidence": _short(edge.get("evidence", ""), 240),
    }


def _normalized_diagnostic(diagnostic: dict[str, Any]) -> dict[str, Any]:
    if diagnostic.get("code") != "missing_artifact_anchor":
        return diagnostic
    expected = diagnostic.get("expected", {})
    if not isinstance(expected, dict):
        expected = {}
    evidence = diagnostic.get("evidence", {})
    if not isinstance(evidence, dict):
        evidence = {}
    anchor_basis = expected.get("anchor_basis")
    role = expected.get("role")
    if anchor_basis and role:
        return diagnostic
    diagnostic = dict(diagnostic)
    diagnostic["code"] = "missing_local_edge"
    diagnostic["message"] = diagnostic.get("message") or "Expected artifact anchor lacks anchor eligibility; preserve the requirement as relation context for repair."
    diagnostic["expected"] = {
        **expected,
        "reason": "missing_artifact_anchor requires role and anchor_basis; this item should be repaired as a local relation, requirement, or constraint unless anchor eligibility is established.",
    }
    repair_hint = diagnostic.get("repair_hint", {})
    if not isinstance(repair_hint, dict):
        repair_hint = {}
    diagnostic["repair_hint"] = {
        **repair_hint,
        "action": "extract_missing_edge",
        "target_pass": "edge_extraction",
    }
    diagnostic["evidence"] = evidence
    return diagnostic


def _diagnostic_for_missing_node(source_id: str, target_id: str, edge_type: str) -> dict[str, Any]:
    return {
        "severity": "warning",
        "code": "missing_operation_anchor" if edge_type == "precedes" else "missing_artifact_anchor",
        "section_id": "",
        "message": "Global stitching referenced a node id that does not exist.",
        "expected": {"node_id": source_id if not source_id.startswith("node::") else target_id},
        "attempted_relation": {"source_id": source_id, "target_id": target_id, "edge_type": edge_type, "scope": SCOPE, "view": VIEW},
        "evidence": {},
        "repair_hint": {"action": "extract_missing_node", "target_pass": "node_extraction"},
    }


def _diagnostic_for_conflict(source: dict[str, Any], target: dict[str, Any], edge_type: str, reason: str) -> dict[str, Any]:
    return {
        "severity": "warning",
        "code": "duplicate_or_conflicting_global_edge",
        "section_id": source.get("section_id", ""),
        "message": reason,
        "expected": {"source_type": source.get("type"), "target_type": target.get("type")},
        "attempted_relation": {"source_id": source["id"], "target_id": target["id"], "edge_type": edge_type, "scope": SCOPE, "view": VIEW},
        "evidence": {},
        "repair_hint": {"action": "review_global_edge", "target_pass": SOURCE_PASS},
    }


def _has_cycle(edges: list[tuple[str, str]]) -> bool:
    outgoing: dict[str, list[str]] = {}
    for source, target in edges:
        outgoing.setdefault(source, []).append(target)
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(node_id: str) -> bool:
        if node_id in visiting:
            return True
        if node_id in visited:
            return False
        visiting.add(node_id)
        for target_id in outgoing.get(node_id, []):
            if visit(target_id):
                return True
        visiting.remove(node_id)
        visited.add(node_id)
        return False

    return any(visit(node_id) for node_id in outgoing)


def _short(text: str, limit: int) -> str:
    compact = " ".join(text.split())
    return compact[:limit]
