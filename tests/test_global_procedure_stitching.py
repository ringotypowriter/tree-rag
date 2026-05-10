from __future__ import annotations

import json
import re

from standardrag.chunking import create_section_chunks
from standardrag.db import SQLiteStore
from standardrag.embeddings import HashEmbeddingClient
from standardrag.ingest import Ingestor
from standardrag.parser import parse_markdown_standard
from standardrag.procedure_stitching import ProcedureStitcher
from standardrag.query import QueryService
from standardrag.schemas import NodeExtraction
from standardrag.vector_store import MemoryVectorStore


class StitchingLLM:
    model = "stitching-test-llm"

    def __init__(self):
        self.calls: list[str] = []

    def complete_json(self, prompt: str) -> dict:
        self.calls.append(prompt)
        if "procedure_stitching" in prompt:
            summary = _graph_summary(prompt)
            standard_id = summary["standard"]["id"]
            operation_by_name = {node["name"]: node["id"] for node in summary["operations"]}
            artifact_by_name = {node["name"]: node["id"] for node in summary["artifacts"]}
            edges = [
                {
                    "source": operation_by_name["说明被测量"],
                    "target": operation_by_name["B 类标准不确定度评定"],
                    "edge_type": "precedes",
                    "label": "global procedure order",
                    "description": "说明被测量是进行 B 类标准不确定度评定前的全局流程步骤。",
                    "evidence": "先说明被测量，再评定标准不确定度分量",
                    "condition_text": "",
                    "modality": "none",
                    "default_value": "",
                    "via": "",
                    "extra": {"reason": "cross-section procedure stitching"},
                }
            ]
            if "B 类标准不确定度" in artifact_by_name:
                edges.append(
                    {
                        "source": operation_by_name["B 类标准不确定度评定"],
                        "target": artifact_by_name["B 类标准不确定度"],
                        "edge_type": "produces",
                        "label": "global procedure output",
                        "description": "B 类评定产生 B 类标准不确定度，供后续合成不确定度使用。",
                        "evidence": "B 类标准不确定度 u_B 可由公式得到",
                        "condition_text": "",
                        "modality": "none",
                        "default_value": "",
                        "via": "",
                        "extra": {"reason": "cross-section artifact flow"},
                    }
                )
            return {
                "standard_id": standard_id,
                "edges": edges,
                "diagnostics": [
                    {
                        "severity": "warning",
                        "code": "missing_operation_anchor",
                        "section_id": f"section::{standard_id.removeprefix('standard::')}::4.1",
                        "message": "Expected global procedure step has no existing operation node anchor.",
                        "expected": {
                            "node_type": "operation",
                            "name": "建立测量模型",
                            "role": "global_procedure_step",
                        },
                        "attempted_relation": {
                            "source_id": operation_by_name["说明被测量"],
                            "target_name": "建立测量模型",
                            "edge_type": "precedes",
                            "scope": "global",
                            "view": "procedure",
                        },
                        "evidence": {
                            "section_id": f"section::{standard_id.removeprefix('standard::')}::4.1",
                            "excerpt": "测量模型相关章节应作为后续不确定度评定的基础。",
                            "reason": "The global flow needs a measurement-model step between measurand and uncertainty evaluation.",
                        },
                        "repair_hint": {
                            "action": "extract_missing_node",
                            "target_pass": "node_extraction",
                            "candidate_type": "operation",
                        },
                    }
                ],
            }

        if "Candidates:" in prompt:
            return {"section_id": _field(prompt, "Section ID"), "chunk_id": _field(prompt, "Chunk ID"), "same_as": []}
        if "\nNodes:\n" in prompt:
            return {"section_id": _field(prompt, "Section ID"), "chunk_id": _field(prompt, "Chunk ID"), "edges": []}
        section_id = _field(prompt, "Section ID")
        chunk_id = _field(prompt, "Chunk ID")
        return {
            "section_id": section_id,
            "chunk_id": chunk_id,
            "nodes": [
                {
                    "local_id": "n1",
                    "type": "operation",
                    "name": "B 类标准不确定度评定" if "B 类" in prompt else "说明被测量",
                    "artifact_type": None,
                    "description": "mock operation",
                    "keywords": ["不确定度评定"],
                    "extra": {},
                    "evidence": "mock evidence",
                    "section_id": section_id,
                }
            ],
        }


def test_procedure_stitcher_persists_global_edges_and_structured_diagnostics(store: SQLiteStore, fixture_markdown: str):
    standard, _, _ = seed_cross_section_procedure(store, fixture_markdown)
    llm = StitchingLLM()

    ProcedureStitcher(store, llm).stitch(standard.id)

    global_edges = [edge for edge in store.list_edges(standard_id=standard.id) if edge["extra"].get("source_pass") == "procedure_stitching"]
    assert {(edge["edge_type"], edge["extra"]["scope"], edge["extra"]["view"]) for edge in global_edges} == {
        ("precedes", "global", "procedure"),
        ("produces", "global", "procedure"),
    }
    assert all(edge["source"] == "llm" and edge["dirty"] == 0 for edge in global_edges)

    diagnostics = store.list_extraction_diagnostics(standard_id=standard.id, status="open")
    assert len(diagnostics) == 1
    diagnostic = diagnostics[0]
    assert diagnostic["pass"] == "procedure_stitching"
    assert diagnostic["severity"] == "warning"
    assert diagnostic["code"] == "missing_operation_anchor"
    assert diagnostic["payload"]["expected"] == {
        "node_type": "operation",
        "name": "建立测量模型",
        "role": "global_procedure_step",
    }
    assert diagnostic["payload"]["repair_hint"]["action"] == "extract_missing_node"


def test_missing_artifact_anchor_without_anchor_basis_is_saved_as_repairable_local_edge_diagnostic(store: SQLiteStore, fixture_markdown: str):
    standard, _, _ = seed_cross_section_procedure(store, fixture_markdown)

    class IneligibleArtifactDiagnosticLLM(StitchingLLM):
        def complete_json(self, prompt: str) -> dict:
            result = super().complete_json(prompt)
            if "procedure_stitching" in prompt:
                result["edges"] = []
                result["diagnostics"] = [
                    {
                        "severity": "warning",
                        "code": "missing_artifact_anchor",
                        "section_id": f"section::{standard.id.removeprefix('standard::')}::5.3",
                        "message": "Rule text was over-entityized as an artifact.",
                        "expected": {
                            "node_type": "artifact",
                            "name": "数值修约与有效数字规则表",
                        },
                        "attempted_relation": {},
                        "evidence": {"excerpt": "估计值和不确定度不应给出过多位数"},
                        "repair_hint": {"action": "extract_missing_node", "target_pass": "node_extraction", "candidate_type": "artifact"},
                    }
                ]
            return result

    ProcedureStitcher(store, IneligibleArtifactDiagnosticLLM()).stitch(standard.id)

    diagnostics = store.list_extraction_diagnostics(standard_id=standard.id, status="open")
    assert diagnostics[0]["code"] == "missing_local_edge"
    assert diagnostics[0]["payload"]["repair_hint"]["target_pass"] == "edge_extraction"
    assert "anchor_basis" in diagnostics[0]["payload"]["expected"]["reason"]


def test_ingest_runs_procedure_stitching_before_embedding_by_default(store: SQLiteStore, vector_store: MemoryVectorStore, embedder: HashEmbeddingClient, fixture_markdown: str):
    llm = StitchingLLM()
    Ingestor(store, vector_store, llm, embedder, extract_workers=1, chunk_max_chars=5000).ingest_markdown(fixture_markdown, source_path="jjf.md")

    assert any("procedure_stitching" in prompt for prompt in llm.calls)
    assert store.list_extraction_diagnostics(status="open")


def test_global_procedure_edges_do_not_depend_on_query_keyword_routing(store: SQLiteStore, fixture_markdown: str):
    standard, first_operation_id, second_operation_id = seed_cross_section_procedure(store, fixture_markdown)
    edge_id = "edge::global-test-precedes"
    first_operation = store.get_node(first_operation_id)
    assert first_operation is not None
    store.insert_global_edges(
        standard.id,
        [
            {
                "id": edge_id,
                "section_id": first_operation["section_id"],
                "chunk_id": None,
                "source_id": first_operation_id,
                "target_id": second_operation_id,
                "edge_type": "precedes",
                "label": "global procedure order",
                "description": "说明被测量先于 B 类标准不确定度评定。",
                "evidence": "先说明被测量，再评定标准不确定度分量",
                "condition_text": "",
                "modality": "none",
                "default_value": "",
                "via_id": None,
                "extra": {"scope": "global", "view": "procedure", "source_pass": "procedure_stitching"},
            }
        ],
    )
    global_edges = [
        edge
        for edge in store.list_edges(standard_id=standard.id)
        if edge.get("extra", {}).get("scope") == "global" and edge.get("extra", {}).get("view") == "procedure"
    ]

    assert edge_id in {edge["id"] for edge in global_edges}
    assert all(edge["edge_type"] == "precedes" for edge in global_edges)


def seed_cross_section_procedure(store: SQLiteStore, fixture_markdown: str):
    standard = parse_markdown_standard(fixture_markdown, source_path="jjf.md")
    chunks = create_section_chunks(standard.sections, fixture_markdown, chunk_token_size=5000)
    measurand_chunk = next(chunk for chunk in chunks if chunk.section_id.endswith("::3.1"))
    b_type_chunk = next(chunk for chunk in chunks if chunk.section_id.endswith("::4.3.3"))
    store.upsert_standard(standard)
    store.upsert_sections(standard.sections)
    store.upsert_chunks(chunks)
    measurand_nodes = NodeExtraction.model_validate(
        {
            "section_id": measurand_chunk.section_id,
            "chunk_id": measurand_chunk.id,
            "nodes": [
                {
                    "local_id": "o1",
                    "type": "operation",
                    "name": "说明被测量",
                    "artifact_type": None,
                    "description": "明确拟测量的量及其状态。",
                    "keywords": ["被测量", "不确定度评定流程"],
                    "extra": {"role": "global procedure start"},
                    "evidence": "被测量是拟测量的量。",
                    "section_id": measurand_chunk.section_id,
                }
            ],
        }
    )
    b_type_nodes = NodeExtraction.model_validate(
        {
            "section_id": b_type_chunk.section_id,
            "chunk_id": b_type_chunk.id,
            "nodes": [
                {
                    "local_id": "o2",
                    "type": "operation",
                    "name": "B 类标准不确定度评定",
                    "artifact_type": None,
                    "description": "根据有关信息或经验评定 B 类标准不确定度。",
                    "keywords": ["不确定度评定", "B 类评定"],
                    "extra": {"role": "global procedure step"},
                    "evidence": "B 类评定的方法是根据有关的信息或经验。",
                    "section_id": b_type_chunk.section_id,
                },
                {
                    "local_id": "a1",
                    "type": "artifact",
                    "name": "B 类标准不确定度",
                    "artifact_type": "other",
                    "description": "B 类评定输出的标准不确定度。",
                    "keywords": ["u_B"],
                    "extra": {"role": "procedure output"},
                    "evidence": "B 类标准不确定度 u_B 可由公式得到。",
                    "section_id": b_type_chunk.section_id,
                },
            ],
        }
    )
    measurand_ids = store.replace_extracted_nodes(measurand_chunk, measurand_nodes)
    b_type_ids = store.replace_extracted_nodes(b_type_chunk, b_type_nodes)
    return standard, measurand_ids["o1"], b_type_ids["o2"]


def _field(prompt: str, label: str) -> str:
    matches = re.findall(rf"{label}:\s*(.+)", prompt)
    if not matches:
        raise AssertionError(f"{label} missing from prompt")
    return matches[-1].strip()


def _graph_summary(prompt: str) -> dict:
    match = re.search(r"Graph Summary JSON:\s*(\{.*\})\s*---输出契约---", prompt, re.DOTALL)
    if match is None:
        raise AssertionError("graph summary missing from prompt")
    return json.loads(match.group(1))
