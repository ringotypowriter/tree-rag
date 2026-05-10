from __future__ import annotations

from pathlib import Path

from standardrag.chunking import create_section_chunks
from standardrag.db import SQLiteStore
from standardrag.documents import Chunk
from standardrag.embeddings import HashEmbeddingClient
from standardrag.parser import parse_markdown_standard
from standardrag.query import QueryService
from standardrag.schemas import EdgeExtraction, NodeExtraction, SameAsCandidate
from standardrag.service import StandardRAG
from standardrag.vector_store import MemoryVectorStore


def seed_b_type_graph(store: SQLiteStore, fixture_markdown: str):
    standard = parse_markdown_standard(fixture_markdown, source_path="jjf.md")
    chunks = create_section_chunks(standard.sections, fixture_markdown, chunk_token_size=5000)
    chunk = next(item for item in chunks if item.section_id.endswith("::4.3.3"))
    store.upsert_standard(standard)
    store.upsert_sections(standard.sections)
    store.upsert_chunks(chunks)
    nodes = NodeExtraction.model_validate(
        {
            "section_id": chunk.section_id,
            "chunk_id": chunk.id,
            "nodes": [
                {
                    "local_id": "n1",
                    "type": "operation",
                    "name": "确定区间半宽度 a",
                    "artifact_type": None,
                    "description": "判断被测量的可能值区间",
                    "keywords": ["区间半宽度", "a"],
                    "extra": {"decision": "从可用信息来源判断被测量可能值区间"},
                    "evidence": "判断被测量的可能值区间 [x̄ - a, x̄ + a]",
                    "section_id": chunk.section_id,
                },
                {
                    "local_id": "n2",
                    "type": "operation",
                    "name": "确定 k",
                    "artifact_type": None,
                    "description": "根据概率分布和要求的概率 p 确定 k",
                    "keywords": ["包含因子", "k"],
                    "extra": {"inputs": ["概率分布", "要求的概率 p"], "output": "包含因子 k"},
                    "evidence": "根据概率分布和要求的概率 p 确定 k",
                    "section_id": chunk.section_id,
                },
                {
                    "local_id": "n3",
                    "type": "operation",
                    "name": "计算 B 类标准不确定度",
                    "artifact_type": None,
                    "description": "计算 u_B = a / k",
                    "keywords": ["B 类评定", "u_B", "分布一致性核查"],
                    "extra": {
                        "purpose": "把区间半宽度和包含因子转换为 B 类标准不确定度。",
                        "inputs": ["区间半宽度 a", "包含因子 k"],
                        "outputs": ["B 类标准不确定度 u_B"],
                        "checks": ["分布一致性核查"],
                        "conditions": ["适用于 B 类标准不确定度评定"],
                        "failure_modes": ["缺少包含因子 k 时不能完成计算"],
                        "artifacts": ["公式 u_B = a / k"],
                        "notes": ["k 按概率分布和要求的概率 p 确定"],
                    },
                    "evidence": "B 类标准不确定度 u_B 可由公式 (21) 得到",
                    "section_id": chunk.section_id,
                },
                {
                    "local_id": "n4",
                    "type": "concept",
                    "name": "包含因子 k",
                    "artifact_type": None,
                    "description": "用于计算 B 类标准不确定度",
                    "keywords": ["k"],
                    "extra": {
                        "definition": "由区间半宽度得到标准不确定度时使用的因子。",
                        "symbols": ["k"],
                        "role": "公式 u_B = a / k 的除数",
                        "constraints": ["根据概率分布和要求的概率 p 确定"],
                        "examples": ["按概率分布查取的 k"],
                    },
                    "evidence": "该倍数就是包含因子 k",
                    "section_id": chunk.section_id,
                },
                {
                    "local_id": "n5",
                    "type": "artifact",
                    "name": "公式 u_B = a / k",
                    "artifact_type": "formula",
                    "description": "B 类标准不确定度计算公式",
                    "keywords": ["u_B", "a", "k", "公式"],
                    "extra": {
                        "formula": "u_B = a / k",
                        "variables": ["u_B: B 类标准不确定度", "a: 区间半宽度", "k: 包含因子"],
                        "lookup_keys": ["概率分布", "要求的概率 p"],
                        "lookup_values": ["根据概率分布和要求的概率 p 确定 k"],
                        "described_steps": ["确定区间半宽度 a", "确定包含因子 k", "计算 u_B"],
                        "source_role": "B 类评定的计算依据",
                    },
                    "evidence": "u_B = a / k",
                    "section_id": chunk.section_id,
                },
                {
                    "local_id": "n6",
                    "type": "concept",
                    "name": "B 类评定方法",
                    "artifact_type": None,
                    "description": "一种基于有关信息或经验而非重复观测来评定标准不确定度的方法。",
                    "keywords": ["B 类评定", "评定方法"],
                    "extra": {"basis": "有关信息或经验"},
                    "evidence": "B 类评定的方法是根据有关的信息或经验。",
                    "section_id": chunk.section_id,
                },
            ],
        }
    )
    local_to_global = store.replace_extracted_nodes(chunk, nodes)
    edges = EdgeExtraction.model_validate(
        {
            "section_id": chunk.section_id,
            "chunk_id": chunk.id,
            "edges": [
                {
                    "source": "n1",
                    "target": "n2",
                    "edge_type": "precedes",
                    "label": "",
                    "description": "",
                    "evidence": "流程图先确定区间半宽度，再确定 k",
                    "condition_text": "",
                    "modality": "none",
                    "default_value": "",
                    "via": "",
                    "extra": {"sequence": "流程图顺序"},
                },
                {
                    "source": "n2",
                    "target": "n3",
                    "edge_type": "precedes",
                    "label": "",
                    "description": "",
                    "evidence": "确定 k 后计算 B 类标准不确定度",
                    "condition_text": "",
                    "modality": "none",
                    "default_value": "",
                    "via": "",
                    "extra": {"sequence": "流程图顺序"},
                },
                {
                    "source": "n3",
                    "target": "n4",
                    "edge_type": "uses",
                    "label": "uses",
                    "description": "",
                    "evidence": "u_B = a / k",
                    "condition_text": "",
                    "modality": "none",
                    "default_value": "",
                    "via": "",
                    "extra": {"role": "formula input"},
                },
                {
                    "source": "n3",
                    "target": "n5",
                    "edge_type": "uses",
                    "label": "uses",
                    "description": "",
                    "evidence": "u_B = a / k",
                    "condition_text": "",
                    "modality": "none",
                    "default_value": "",
                    "via": "",
                    "extra": {"role": "calculation formula"},
                },
                {
                    "source": "n3",
                    "target": "n6",
                    "edge_type": "applies_when",
                    "label": "适用条件",
                    "description": "B 类评定适用于根据有关信息或经验评定标准不确定度。",
                    "evidence": "B 类评定的方法是根据有关的信息或经验。",
                    "condition_text": "根据有关信息或经验而非重复观测评定标准不确定度时",
                    "modality": "when_needed",
                    "default_value": "",
                    "via": "",
                    "extra": {},
                },
            ],
        }
    )
    edges.validate_references({node.local_id for node in nodes.nodes})
    store.replace_extracted_edges(chunk, edges, local_to_global)
    return standard, chunk, local_to_global


def test_embedding_records_use_slim_retrieval_targets(store: SQLiteStore, fixture_markdown: str):
    standard, _, _ = seed_b_type_graph(store, fixture_markdown)

    records = store.embedding_records(standard_id=standard.id)
    object_types = {record["object_type"] for record in records}
    edge_records = [record for record in records if record["object_type"] == "edge"]

    assert {"view_query", "node", "chunk"} <= object_types
    assert "section" not in object_types
    assert edge_records
    assert all(
        record["metadata"]["edge_type"] in {"applies_when", "requires", "defaults_to"}
        or record["metadata"]["condition_text"]
        for record in edge_records
    )
    assert {record["metadata"]["edge_type"] for record in edge_records} == {"applies_when"}


def test_sqlite_persistence_records_sections_chunks_nodes_edges(store: SQLiteStore, fixture_markdown: str):
    standard, chunk, local_to_global = seed_b_type_graph(store, fixture_markdown)

    assert store.list_standards()[0]["id"] == standard.id
    assert len(store.list_sections(standard.id)) == 6
    stored_chunk = store.get_chunk(chunk.id)
    stored_node = store.get_node(local_to_global["n3"])
    assert stored_chunk is not None
    assert stored_node is not None
    assert stored_chunk["section_id"] == chunk.section_id
    assert stored_node["name"] == "计算 B 类标准不确定度"
    assert stored_node["keywords"] == ["B 类评定", "u_B", "分布一致性核查"]
    assert stored_node["extra"]["inputs"] == ["区间半宽度 a", "包含因子 k"]
    assert stored_node["extra"]["checks"] == ["分布一致性核查"]
    stored_edges = store.list_edges(standard_id=standard.id)
    concept_edge = next(edge for edge in stored_edges if edge["edge_type"] == "uses" and edge["target_id"] == local_to_global["n4"])
    artifact_edge = next(edge for edge in stored_edges if edge["edge_type"] == "uses" and edge["target_id"] == local_to_global["n5"])
    assert concept_edge["extra"]["role"] == "formula input"
    assert artifact_edge["extra"]["role"] == "calculation formula"


def test_world_tree_graph_synthesizes_display_standard_and_section_nodes(store: SQLiteStore, fixture_markdown: str, embedder: HashEmbeddingClient):
    standard, chunk, local_to_global = seed_b_type_graph(store, fixture_markdown)
    service = StandardRAG(store, vector_store=MemoryVectorStore(), embedder=embedder)

    graph = service.graph(standard_id=standard.id, section_id=chunk.section_id, graph_mode="world_tree")

    nodes = {node["id"]: node for node in graph["nodes"]}
    edges = {(edge["source_id"], edge["target_id"], edge["edge_type"]) for edge in graph["edges"]}
    standard_display_id = f"display::standard::{standard.id}"
    section_display_id = f"display::section::{chunk.section_id}"
    assert nodes[standard_display_id]["kind"] == "display"
    assert nodes[standard_display_id]["display_type"] == "standard"
    assert nodes[section_display_id]["kind"] == "display"
    assert nodes[section_display_id]["display_type"] == "section"
    assert nodes[local_to_global["n3"]]["kind"] == "semantic"
    assert (standard_display_id, section_display_id, "contains") in edges
    assert (section_display_id, local_to_global["n3"], "contains") in edges
    assert not any(edge["kind"] == "semantic" for edge in graph["edges"])


def test_hybrid_world_tree_keeps_semantic_edges(store: SQLiteStore, fixture_markdown: str, embedder: HashEmbeddingClient):
    standard, chunk, local_to_global = seed_b_type_graph(store, fixture_markdown)
    service = StandardRAG(store, vector_store=MemoryVectorStore(), embedder=embedder)

    graph = service.graph(standard_id=standard.id, section_id=chunk.section_id, graph_mode="hybrid")

    assert any(edge["kind"] == "semantic" and edge["edge_type"] == "uses" and edge["target_id"] == local_to_global["n5"] for edge in graph["edges"])


class FixedSearchVectorStore(MemoryVectorStore):
    def __init__(self, hits: list[dict]):
        super().__init__()
        self.hits = hits
        self.search_calls = 0

    def search(self, vector: list[float], top_k: int, *, where: str | None = None) -> list[dict]:
        self.search_calls += 1
        return self.hits[:top_k]


def seed_four_step_procedure(store: SQLiteStore, fixture_markdown: str):
    standard = parse_markdown_standard(fixture_markdown, source_path="jjf.md")
    chunks = create_section_chunks(standard.sections, fixture_markdown, chunk_token_size=5000)
    chunk = next(item for item in chunks if item.section_id.endswith("::4.3.3"))
    store.upsert_standard(standard)
    store.upsert_sections(standard.sections)
    store.upsert_chunks(chunks)
    nodes = NodeExtraction.model_validate(
        {
            "section_id": chunk.section_id,
            "chunk_id": chunk.id,
            "nodes": [
                {
                    "local_id": "o1",
                    "type": "operation",
                    "name": "准备前置步骤",
                    "artifact_type": None,
                    "description": "准备前置步骤。",
                    "keywords": ["前置"],
                    "extra": {},
                    "evidence": "先准备前置步骤。",
                    "section_id": chunk.section_id,
                },
                {
                    "local_id": "o2",
                    "type": "operation",
                    "name": "执行中间步骤",
                    "artifact_type": None,
                    "description": "执行中间步骤。",
                    "keywords": ["中间"],
                    "extra": {},
                    "evidence": "然后执行中间步骤。",
                    "section_id": chunk.section_id,
                },
                {
                    "local_id": "o3",
                    "type": "operation",
                    "name": "检查后续步骤",
                    "artifact_type": None,
                    "description": "检查后续步骤。",
                    "keywords": ["后续"],
                    "extra": {},
                    "evidence": "随后检查后续步骤。",
                    "section_id": chunk.section_id,
                },
                {
                    "local_id": "o4",
                    "type": "operation",
                    "name": "归档最终结果",
                    "artifact_type": None,
                    "description": "归档最终结果。",
                    "keywords": ["最终"],
                    "extra": {},
                    "evidence": "最后归档最终结果。",
                    "section_id": chunk.section_id,
                },
            ],
        }
    )
    ids = store.replace_extracted_nodes(chunk, nodes)
    edges = EdgeExtraction.model_validate(
        {
            "section_id": chunk.section_id,
            "chunk_id": chunk.id,
            "edges": [
                {
                    "source": "o1",
                    "target": "o2",
                    "edge_type": "precedes",
                    "label": "",
                    "description": "",
                    "evidence": "先准备前置步骤，然后执行中间步骤。",
                    "condition_text": "",
                    "modality": "none",
                    "default_value": "",
                    "via": "",
                    "extra": {},
                },
                {
                    "source": "o2",
                    "target": "o3",
                    "edge_type": "precedes",
                    "label": "",
                    "description": "",
                    "evidence": "执行中间步骤后检查后续步骤。",
                    "condition_text": "",
                    "modality": "none",
                    "default_value": "",
                    "via": "",
                    "extra": {},
                },
                {
                    "source": "o3",
                    "target": "o4",
                    "edge_type": "precedes",
                    "label": "",
                    "description": "",
                    "evidence": "检查后续步骤后归档最终结果。",
                    "condition_text": "",
                    "modality": "none",
                    "default_value": "",
                    "via": "",
                    "extra": {},
                },
            ],
        }
    )
    edges.validate_references({node.local_id for node in nodes.nodes})
    store.replace_extracted_edges(chunk, edges, ids)
    return standard, ids


def test_local_scope_renders_three_hop_section_window_by_default(store: SQLiteStore, fixture_markdown: str, embedder: HashEmbeddingClient):
    standard, ids = seed_four_step_procedure(store, fixture_markdown)
    hit = {
        "object_type": "view_query",
        "object_id": "view-query::middle",
        "standard_id": standard.id,
        "section_id": next(node for node in store.list_nodes(standard_id=standard.id) if node["id"] == ids["o2"])["section_id"],
        "text": "如何进行中间步骤",
        "metadata": {
            "view": "procedure",
            "anchor_node_id": ids["o2"],
            "anchor_node_type": "operation",
            "anchor_node_name": "执行中间步骤",
        },
        "_distance": 0.01,
    }

    rendered = QueryService(store, FixedSearchVectorStore([hit]), embedder).query("如何进行中间步骤？").rendered

    assert "准备前置步骤" in rendered
    assert "执行中间步骤" in rendered
    assert "检查后续步骤" in rendered
    assert "归档最终结果" in rendered


def test_hops_limits_local_scope_expansion(store: SQLiteStore, fixture_markdown: str, embedder: HashEmbeddingClient):
    standard, ids = seed_four_step_procedure(store, fixture_markdown)
    hit = {
        "object_type": "view_query",
        "object_id": "view-query::middle",
        "standard_id": standard.id,
        "section_id": next(node for node in store.list_nodes(standard_id=standard.id) if node["id"] == ids["o2"])["section_id"],
        "text": "如何进行中间步骤",
        "metadata": {
            "view": "procedure",
            "anchor_node_id": ids["o2"],
            "anchor_node_type": "operation",
            "anchor_node_name": "执行中间步骤",
        },
        "_distance": 0.01,
    }

    rendered = QueryService(store, FixedSearchVectorStore([hit]), embedder).query("如何进行中间步骤？", scope="local", hops=1).rendered

    assert "准备前置步骤" in rendered
    assert "执行中间步骤" in rendered
    assert "检查后续步骤" in rendered
    assert "归档最终结果" not in rendered


def test_full_scope_renders_precedes_component_within_hops(store: SQLiteStore, fixture_markdown: str, embedder: HashEmbeddingClient):
    standard, ids = seed_four_step_procedure(store, fixture_markdown)
    hit = {
        "object_type": "view_query",
        "object_id": "view-query::middle",
        "standard_id": standard.id,
        "section_id": next(node for node in store.list_nodes(standard_id=standard.id) if node["id"] == ids["o2"])["section_id"],
        "text": "如何进行中间步骤",
        "metadata": {
            "view": "procedure",
            "anchor_node_id": ids["o2"],
            "anchor_node_type": "operation",
            "anchor_node_name": "执行中间步骤",
        },
        "_distance": 0.01,
    }

    rendered = QueryService(store, FixedSearchVectorStore([hit]), embedder).query("如何进行中间步骤？", scope="full", hops=3).rendered

    assert "准备前置步骤" in rendered
    assert "执行中间步骤" in rendered
    assert "检查后续步骤" in rendered
    assert "归档最终结果" in rendered


def test_rendered_source_text_uses_complete_chunk_text_not_llm_evidence(store: SQLiteStore, embedder: HashEmbeddingClient):
    markdown = """# Example Standard

## 1 Procedure

Authoritative source sentence: calibrate the instrument before recording the result.
Second source sentence: keep the complete chunk instead of clipping to the evidence sentence.
"""
    standard = parse_markdown_standard(markdown, source_path="example.md")
    chunks = create_section_chunks(standard.sections, markdown, chunk_token_size=5000)
    chunk = chunks[0]
    store.upsert_standard(standard)
    store.upsert_sections(standard.sections)
    store.upsert_chunks(chunks)
    nodes = NodeExtraction.model_validate(
        {
            "section_id": chunk.section_id,
            "chunk_id": chunk.id,
            "nodes": [
                {
                    "local_id": "op",
                    "type": "operation",
                    "name": "Calibrate instrument",
                    "artifact_type": None,
                    "description": "LLM digest should not be the primary rendered evidence.",
                    "keywords": ["calibrate"],
                    "extra": {},
                    "evidence": "Hallucinated evidence that is not present in the source chunk.",
                    "section_id": chunk.section_id,
                }
            ],
        }
    )
    ids = store.replace_extracted_nodes(chunk, nodes)

    result = QueryService(store, FixedSearchVectorStore([{"object_type": "node", "object_id": ids["op"], "_distance": 0.01}]), embedder).query(
        "how to calibrate?", top_k=1
    )

    assert "Source text:" in result.rendered
    assert "Authoritative source sentence" in result.rendered
    assert "Second source sentence" in result.rendered
    assert "Hallucinated evidence" not in result.rendered
    assert result.rendered.index("Source text:") < result.rendered.index("Notes:")


def seed_measurand_graph(store: SQLiteStore, fixture_markdown: str):
    standard = parse_markdown_standard(fixture_markdown, source_path="jjf.md")
    chunks = create_section_chunks(standard.sections, fixture_markdown, chunk_token_size=5000)
    chunk = next(item for item in chunks if item.section_id.endswith("::3.1"))
    store.upsert_standard(standard)
    store.upsert_sections(standard.sections)
    store.upsert_chunks(chunks)
    nodes = NodeExtraction.model_validate(
        {
            "section_id": chunk.section_id,
            "chunk_id": chunk.id,
            "nodes": [
                {
                    "local_id": "c1",
                    "type": "concept",
                    "name": "被测量",
                    "artifact_type": None,
                    "description": "被测量是拟测量的量。",
                    "keywords": ["被测量", "拟测量的量"],
                    "extra": {"definition": "拟测量的量", "notes": ["说明应包括量的种类和相关状态"]},
                    "evidence": "被测量是拟测量的量。",
                    "section_id": chunk.section_id,
                },
                {
                    "local_id": "o1",
                    "type": "operation",
                    "name": "说明被测量",
                    "artifact_type": None,
                    "description": "完整描述被测量的量的种类，以及含有该量的现象、物体或物质状态。",
                    "keywords": ["说明被测量"],
                    "extra": {"purpose": "明确测量目标"},
                    "evidence": "对被测量的说明要求了解量的种类。",
                    "section_id": chunk.section_id,
                },
                {
                    "local_id": "o2",
                    "type": "operation",
                    "name": "检查并修正因测量条件改变导致的被测量偏差",
                    "artifact_type": None,
                    "description": "当测量条件改变导致实际被测量与定义的被测量不一致时，评估影响并进行必要修正。",
                    "keywords": ["修正", "被测量偏差"],
                    "extra": {"action": "进行必要的修正"},
                    "evidence": "有时由于测量条件改变，实际被测量可能不同于定义的被测量。",
                    "section_id": chunk.section_id,
                },
            ],
        }
    )
    local_to_global = store.replace_extracted_nodes(chunk, nodes)
    edges = EdgeExtraction.model_validate(
        {
            "section_id": chunk.section_id,
            "chunk_id": chunk.id,
            "edges": [
                {
                    "source": "o1",
                    "target": "o2",
                    "edge_type": "precedes",
                    "label": "",
                    "description": "",
                    "evidence": "先说明被测量，再检查测量条件改变造成的偏差。",
                    "condition_text": "",
                    "modality": "none",
                    "default_value": "",
                    "via": "",
                    "extra": {},
                }
            ],
        }
    )
    edges.validate_references({node.local_id for node in nodes.nodes})
    store.replace_extracted_edges(chunk, edges, local_to_global)
    return standard, chunk, local_to_global


def test_concept_anchor_renders_definition_view_instead_of_procedure(
    store: SQLiteStore,
    fixture_markdown: str,
    embedder: HashEmbeddingClient,
):
    _, _, local_to_global = seed_measurand_graph(store, fixture_markdown)
    vectors = FixedSearchVectorStore(
        [
            {"object_type": "node", "object_id": local_to_global["c1"], "_distance": 0.01},
            {"object_type": "node", "object_id": local_to_global["o1"], "_distance": 0.08},
            {"object_type": "node", "object_id": local_to_global["o2"], "_distance": 0.12},
        ]
    )

    result = QueryService(store, vectors, embedder).query("什么是被测量？", top_k=3, debug=True)

    assert "# Concept from source text" in result.rendered
    assert "## 被测量" in result.rendered
    assert "被测量是拟测量的量" in result.rendered
    assert "Related operations:" in result.rendered
    assert "说明被测量" in result.rendered
    assert "# Procedure from source text" not in result.rendered
    assert "### Step" not in result.rendered
    assert result.debug is not None
    assert result.debug["answer_plan"]["primary_view"] == "concept_definition"


def test_artifact_anchor_does_not_promote_concept_to_procedure_view(
    store: SQLiteStore,
    fixture_markdown: str,
    embedder: HashEmbeddingClient,
):
    standard, _, local_to_global = seed_b_type_graph(store, fixture_markdown)
    records = store.embedding_records(standard_id=standard.id)
    flow_artifact = next(record for record in records if record["object_id"] == local_to_global["n5"])
    formula_concept = next(record for record in records if record["object_id"] == local_to_global["n4"])
    vectors = FixedSearchVectorStore(
        [
            {**formula_concept, "_distance": 0.01},
            {**flow_artifact, "_distance": 0.02},
        ]
    )

    result = QueryService(store, vectors, embedder).query("什么是包含因子？", top_k=2, debug=True)

    assert "# Concept from source text" in result.rendered
    assert "## 包含因子 k" in result.rendered
    assert "# Procedure from source text" not in result.rendered
    assert result.debug is not None
    assert result.debug["answer_plan"]["primary_view"] == "concept_definition"


def test_concept_view_queries_use_controlled_aliases_with_hard_cap(
    store: SQLiteStore,
    fixture_markdown: str,
):
    standard, _, local_to_global = seed_b_type_graph(store, fixture_markdown)
    records = [
        record
        for record in store.embedding_records(standard_id=standard.id)
        if record["object_type"] == "view_query" and record["metadata"]["anchor_node_id"] == local_to_global["n6"]
    ]
    texts = {record["text"] for record in records}

    assert len(records) <= 33
    assert "B类标准不确定度 如何评定" in texts
    assert "B类标准不确定度 什么时候适用" in texts
    assert "B 类评定方法 的适用条件" in texts
    assert "如何进行 B 类评定方法" in texts
    assert "如何进行 标准不确定度" not in texts
    assert "如何进行 有关信息或经验" not in texts


def seed_isolated_definition_concept(store: SQLiteStore, fixture_markdown: str):
    standard = parse_markdown_standard(fixture_markdown, source_path="jjf.md")
    chunks = create_section_chunks(standard.sections, fixture_markdown, chunk_token_size=5000)
    chunk = chunks[0]
    store.upsert_standard(standard)
    store.upsert_sections(standard.sections)
    store.upsert_chunks(chunks)
    nodes = NodeExtraction.model_validate(
        {
            "section_id": chunk.section_id,
            "chunk_id": chunk.id,
            "nodes": [
                {
                    "local_id": "isolated",
                    "type": "concept",
                    "name": "孤立术语",
                    "artifact_type": None,
                    "description": "只有定义说明，没有操作支撑。",
                    "keywords": ["孤立术语"],
                    "extra": {},
                    "evidence": "孤立术语用于定义说明。",
                    "section_id": chunk.section_id,
                }
            ],
        }
    )
    local_to_global = store.replace_extracted_nodes(chunk, nodes)
    return standard, chunk, local_to_global["isolated"]


def test_operation_view_queries_cover_procedure_and_condition_aliases(store: SQLiteStore, fixture_markdown: str):
    standard, _, local_to_global = seed_b_type_graph(store, fixture_markdown)

    records = [
        record
        for record in store.embedding_records(standard_id=standard.id)
        if record["object_type"] == "view_query" and record["metadata"]["anchor_node_id"] == local_to_global["n3"]
    ]
    texts = {record["text"] for record in records}
    views = {record["metadata"]["view"] for record in records}

    assert {"concept_definition", "procedure", "condition"} <= views
    assert "什么是 计算 B 类标准不确定度" in texts
    assert "计算 B 类标准不确定度 的适用条件" in texts
    assert "B 类评定 什么时候适用" in texts
    assert "如何进行 计算 B 类标准不确定度" in texts


def test_operation_view_queries_use_five_aliases(store: SQLiteStore, fixture_markdown: str):
    standard = parse_markdown_standard(fixture_markdown, source_path="jjf.md")
    chunks = create_section_chunks(standard.sections, fixture_markdown, chunk_token_size=5000)
    chunk = chunks[0]
    store.upsert_standard(standard)
    store.upsert_sections(standard.sections)
    store.upsert_chunks(chunks)
    nodes = NodeExtraction.model_validate(
        {
            "section_id": chunk.section_id,
            "chunk_id": chunk.id,
            "nodes": [
                {
                    "local_id": "op",
                    "type": "operation",
                    "name": "执行目标步骤",
                    "artifact_type": None,
                    "description": "用于验证 operation alias cap。",
                    "keywords": ["别名一号", "别名二号", "别名三号", "别名四号", "别名五号"],
                    "extra": {},
                    "evidence": "执行目标步骤。",
                    "section_id": chunk.section_id,
                }
            ],
        }
    )
    ids = store.replace_extracted_nodes(chunk, nodes)

    texts = {
        record["text"]
        for record in store.embedding_records(standard_id=standard.id)
        if record["object_type"] == "view_query"
        and record["metadata"]["anchor_node_id"] == ids["op"]
        and record["metadata"]["view"] == "procedure"
    }

    assert "如何进行 别名四号" in texts
    assert "如何进行 别名五号" not in texts


def test_view_queries_are_claimed_by_first_node_in_standard_order(store: SQLiteStore, fixture_markdown: str):
    standard = parse_markdown_standard(fixture_markdown, source_path="jjf.md")
    chunks = create_section_chunks(standard.sections, fixture_markdown, chunk_token_size=5000)
    first_chunk, later_chunk = chunks[0], chunks[1]
    store.upsert_standard(standard)
    store.upsert_sections(standard.sections)
    store.upsert_chunks(chunks)
    first_ids = store.replace_extracted_nodes(
        first_chunk,
        NodeExtraction.model_validate(
            {
                "section_id": first_chunk.section_id,
                "chunk_id": first_chunk.id,
                "nodes": [
                    {
                        "local_id": "first",
                        "type": "operation",
                        "name": "先到步骤",
                        "artifact_type": None,
                        "description": "先出现的节点占用共享检索入口。",
                        "keywords": ["共享入口"],
                        "extra": {},
                        "evidence": "先到步骤。",
                        "section_id": first_chunk.section_id,
                    }
                ],
            }
        ),
    )
    later_ids = store.replace_extracted_nodes(
        later_chunk,
        NodeExtraction.model_validate(
            {
                "section_id": later_chunk.section_id,
                "chunk_id": later_chunk.id,
                "nodes": [
                    {
                        "local_id": "later",
                        "type": "operation",
                        "name": "后到步骤",
                        "artifact_type": None,
                        "description": "后出现的节点不得复用已占用的检索入口。",
                        "keywords": ["共享入口"],
                        "extra": {},
                        "evidence": "后到步骤。",
                        "section_id": later_chunk.section_id,
                    }
                ],
            }
        ),
    )

    records = [record for record in store.embedding_records(standard_id=standard.id) if record["object_type"] == "view_query"]
    shared_records = [record for record in records if record["text"] == "如何进行 共享入口"]
    later_chunk_records = store.embedding_records(standard_id=standard.id, chunk_id=later_chunk.id)

    assert [record["metadata"]["anchor_node_id"] for record in shared_records] == [first_ids["first"]]
    assert not any(
        record["object_type"] == "view_query"
        and record["text"] == "如何进行 共享入口"
        and record["metadata"]["anchor_node_id"] == later_ids["later"]
        for record in later_chunk_records
    )


def test_definition_only_concepts_do_not_generate_unsupported_view_queries(store: SQLiteStore, fixture_markdown: str):
    standard, _, concept_id = seed_isolated_definition_concept(store, fixture_markdown)

    records = [
        record
        for record in store.embedding_records(standard_id=standard.id)
        if record["object_type"] == "view_query" and record["metadata"]["anchor_node_id"] == concept_id
    ]
    views = {record["metadata"]["view"] for record in records}

    assert "concept_definition" in views
    assert "condition" not in views
    assert "procedure" not in views


def test_same_as_equivalent_hits_collapse_to_query_specific_representative(
    store: SQLiteStore,
    fixture_markdown: str,
    embedder: HashEmbeddingClient,
):
    standard, chunk, _ = seed_b_type_graph(store, fixture_markdown)
    alias_nodes = NodeExtraction.model_validate(
        {
            "section_id": chunk.section_id,
            "chunk_id": chunk.id,
            "nodes": [
                {
                    "local_id": "broad",
                    "type": "concept",
                    "name": "测量不确定度的A类与B类评定",
                    "artifact_type": None,
                    "description": "A 类评定与 B 类评定是测量不确定度分量的两类评定路径。",
                    "keywords": ["A类评定", "B类评定"],
                    "extra": {},
                    "evidence": "A类评定和B类评定。",
                    "section_id": chunk.section_id,
                },
                {
                    "local_id": "specific",
                    "type": "concept",
                    "name": "测量不确定度的B类评定",
                    "artifact_type": None,
                    "description": "B 类评定是采用不同于 A 类评定的方法评定测量不确定度分量。",
                    "keywords": ["B类评定"],
                    "extra": {},
                    "evidence": "B类评定。",
                    "section_id": chunk.section_id,
                },
            ],
        }
    )
    ids = store.replace_extracted_nodes(chunk, alias_nodes)
    store.insert_same_as_edges(
        standard.id,
        chunk.section_id,
        chunk.id,
        [
            SameAsCandidate(
                source_node_id=ids["broad"],
                target_node_id=ids["specific"],
                evidence="Both discuss B 类评定 terminology.",
                description="same terminology family",
            )
        ],
    )
    broad_hit = {
        "object_type": "view_query",
        "object_id": f"view-query::{ids['broad']}::concept_definition::x",
        "text": "什么是 B类评定",
        "metadata": {"anchor_node_id": ids["broad"], "anchor_node_name": "测量不确定度的A类与B类评定", "anchor_node_type": "concept", "view": "concept_definition"},
        "_distance": 0.01,
    }
    specific_hit = {
        "object_type": "view_query",
        "object_id": f"view-query::{ids['specific']}::concept_definition::x",
        "text": "什么是 B类评定",
        "metadata": {"anchor_node_id": ids["specific"], "anchor_node_name": "测量不确定度的B类评定", "anchor_node_type": "concept", "view": "concept_definition"},
        "_distance": 0.01,
    }

    result = QueryService(store, FixedSearchVectorStore([broad_hit, specific_hit]), embedder).query("什么是B类评定?", top_k=2, debug=True)

    assert result.debug is not None
    assert result.debug["answer_plan"]["primary_anchor_id"] == ids["specific"]
    hit_ids = [hit["object_id"] for hit in result.debug["hits"]]
    assert hit_ids[0] == specific_hit["object_id"]
    assert broad_hit["object_id"] not in hit_ids
    assert {broad_hit["object_id"], specific_hit["object_id"]} <= {hit["object_id"] for hit in result.debug["raw_hits"]}


def test_concept_view_query_anchor_renders_requested_view(
    store: SQLiteStore,
    fixture_markdown: str,
    embedder: HashEmbeddingClient,
):
    standard, _, local_to_global = seed_b_type_graph(store, fixture_markdown)
    records = store.embedding_records(standard_id=standard.id)
    definition_record = next(
        record
        for record in records
        if record["object_type"] == "view_query"
        and record["metadata"]["anchor_node_id"] == local_to_global["n6"]
        and record["metadata"]["view"] == "concept_definition"
        and record["text"] == "什么是 B 类评定方法"
    )
    procedure_record = next(
        record
        for record in records
        if record["object_type"] == "view_query"
        and record["metadata"]["anchor_node_id"] == local_to_global["n6"]
        and record["metadata"]["view"] == "procedure"
        and record["text"] == "如何进行 B 类评定方法"
    )

    definition_result = QueryService(store, FixedSearchVectorStore([{**definition_record, "_distance": 0.01}]), embedder).query(
        "什么是B类评定？", top_k=1, debug=True
    )
    procedure_result = QueryService(store, FixedSearchVectorStore([{**procedure_record, "_distance": 0.01}]), embedder).query(
        "如何进行B类评定？", top_k=1, debug=True
    )

    assert "# Concept from source text" in definition_result.rendered
    assert "## B 类评定方法" in definition_result.rendered
    assert definition_result.debug is not None
    assert definition_result.debug["answer_plan"]["primary_view"] == "concept_definition"
    assert "# Procedure from source text" in procedure_result.rendered
    assert "确定区间半宽度 a" in procedure_result.rendered
    assert "计算 B 类标准不确定度" in procedure_result.rendered
    assert procedure_result.debug is not None
    assert procedure_result.debug["answer_plan"]["primary_view"] == "procedure"


def test_procedure_concept_view_anchor_resolves_to_connected_operation(
    store: SQLiteStore,
    fixture_markdown: str,
    embedder: HashEmbeddingClient,
):
    standard, _, local_to_global = seed_b_type_graph(store, fixture_markdown)
    concept_node = store.get_node(local_to_global["n6"])
    assert concept_node is not None
    concept_hit = {
        "object_type": "view_query",
        "object_id": f"view-query::{local_to_global['n6']}::procedure::x",
        "standard_id": standard.id,
        "section_id": concept_node["section_id"],
        "text": "如何进行 B 类评定",
        "metadata": {
            "anchor_node_id": local_to_global["n6"],
            "anchor_node_name": "B 类评定方法",
            "anchor_node_type": "concept",
            "view": "procedure",
        },
        "_distance": 0.01,
    }

    result = QueryService(store, FixedSearchVectorStore([concept_hit]), embedder).query("如何进行B类评定？", top_k=1, debug=True)

    assert result.debug is not None
    assert result.debug["answer_plan"]["primary_view"] == "procedure"
    assert result.debug["answer_plan"]["primary_anchor_id"] == local_to_global["n3"]
    assert "计算 B 类标准不确定度" in result.rendered


def test_procedure_concept_view_anchor_resolves_without_second_retrieval(
    store: SQLiteStore,
    fixture_markdown: str,
    embedder: HashEmbeddingClient,
):
    standard, _, local_to_global = seed_b_type_graph(store, fixture_markdown)
    concept_node = store.get_node(local_to_global["n6"])
    assert concept_node is not None
    concept_hit = {
        "object_type": "view_query",
        "object_id": f"view-query::{local_to_global['n6']}::procedure::x",
        "standard_id": standard.id,
        "section_id": concept_node["section_id"],
        "text": "如何进行 B 类评定",
        "metadata": {
            "anchor_node_id": local_to_global["n6"],
            "anchor_node_name": "B 类评定方法",
            "anchor_node_type": "concept",
            "view": "procedure",
        },
        "_distance": 0.01,
    }
    vector_store = FixedSearchVectorStore([concept_hit])

    result = QueryService(store, vector_store, embedder).query("如何进行B类评定？", top_k=1, debug=True)

    assert result.debug is not None
    assert result.debug["answer_plan"]["primary_anchor_id"] == local_to_global["n3"]
    assert vector_store.search_calls == 1


def test_stale_procedure_view_query_for_definition_only_concept_is_ignored(
    store: SQLiteStore,
    fixture_markdown: str,
    embedder: HashEmbeddingClient,
):
    standard, _, concept_id = seed_isolated_definition_concept(store, fixture_markdown)
    concept = store.get_node(concept_id)
    assert concept is not None
    stale_procedure_hit = {
        "object_type": "view_query",
        "object_id": f"view-query::{concept_id}::procedure::stale",
        "standard_id": standard.id,
        "section_id": concept["section_id"],
        "text": "如何进行 孤立术语",
        "metadata": {
            "anchor_node_id": concept_id,
            "anchor_node_name": "孤立术语",
            "anchor_node_type": "concept",
            "view": "procedure",
        },
        "_distance": 0.01,
    }
    definition_hit = {
        "object_type": "view_query",
        "object_id": f"view-query::{concept_id}::concept_definition::x",
        "standard_id": standard.id,
        "section_id": concept["section_id"],
        "text": "什么是 孤立术语",
        "metadata": {
            "anchor_node_id": concept_id,
            "anchor_node_name": "孤立术语",
            "anchor_node_type": "concept",
            "view": "concept_definition",
        },
        "_distance": 0.011,
    }

    result = QueryService(store, FixedSearchVectorStore([stale_procedure_hit, definition_hit]), embedder).query("如何进行孤立术语？", top_k=2, debug=True)

    assert result.debug is not None
    assert result.debug["answer_plan"]["primary_view"] == "concept_definition"
    assert result.debug["answer_plan"]["primary_anchor_id"] == concept_id
    assert "# Procedure from source text" not in result.rendered


def test_condition_view_query_anchor_renders_when_view(
    store: SQLiteStore,
    fixture_markdown: str,
    embedder: HashEmbeddingClient,
):
    standard, _, local_to_global = seed_b_type_graph(store, fixture_markdown)
    records = store.embedding_records(standard_id=standard.id)
    condition_record = next(
        record
        for record in records
        if record["object_type"] == "view_query"
        and record["metadata"]["anchor_node_id"] == local_to_global["n6"]
        and record["metadata"]["view"] == "condition"
        and record["text"] == "B 类评定方法 的适用条件"
    )

    result = QueryService(store, FixedSearchVectorStore([{**condition_record, "_distance": 0.01}]), embedder).query(
        "B类评定什么时候适用？", top_k=1, debug=True
    )

    assert "# Conditions from source text" in result.rendered
    assert "Applicable when:" in result.rendered
    assert "- 根据有关信息或经验而非重复观测评定标准不确定度时" in result.rendered
    assert "Required conditions:" not in result.rendered
    assert "Default behavior:" not in result.rendered
    assert "Rule details:" in result.rendered
    assert "- B 类评定适用于根据有关信息或经验评定标准不确定度。" in result.rendered
    assert "Related steps:" in result.rendered
    assert "计算 B 类标准不确定度" in result.rendered
    assert result.debug is not None
    assert result.debug["answer_plan"]["primary_view"] == "condition"


def test_stale_condition_view_query_without_condition_edge_is_ignored(
    store: SQLiteStore,
    fixture_markdown: str,
    embedder: HashEmbeddingClient,
):
    standard, _, local_to_global = seed_measurand_graph(store, fixture_markdown)
    concept = store.get_node(local_to_global["c1"])
    assert concept is not None
    procedure_record = next(
        record
        for record in store.embedding_records(standard_id=standard.id)
        if record["object_type"] == "view_query"
        and record["metadata"]["anchor_node_id"] == local_to_global["o1"]
        and record["metadata"]["view"] == "procedure"
        and record["text"] == "如何进行 说明被测量"
    )
    stale_condition_hit = {
        "object_type": "view_query",
        "object_id": f"view-query::{local_to_global['c1']}::condition::stale",
        "standard_id": standard.id,
        "section_id": concept["section_id"],
        "text": "被测量 怎么选择",
        "metadata": {
            "anchor_node_id": local_to_global["c1"],
            "anchor_node_name": "被测量",
            "anchor_node_type": "concept",
            "view": "condition",
        },
        "_distance": 0.01,
    }

    result = QueryService(store, FixedSearchVectorStore([stale_condition_hit, {**procedure_record, "_distance": 0.011}]), embedder).query(
        "如何确定被测量？", top_k=2, debug=True
    )

    assert result.debug is not None
    assert result.debug["answer_plan"]["primary_view"] == "procedure"
    assert result.debug["answer_plan"]["primary_anchor_id"] == local_to_global["o1"]
    assert "# Procedure from source text" in result.rendered
    assert "No indexed evidence matched" not in result.rendered


def test_condition_edge_anchor_renders_when_view(
    store: SQLiteStore,
    fixture_markdown: str,
    embedder: HashEmbeddingClient,
):
    standard, _, _ = seed_b_type_graph(store, fixture_markdown)
    condition_edge_record = next(record for record in store.embedding_records(standard_id=standard.id) if record["object_type"] == "edge")

    result = QueryService(store, FixedSearchVectorStore([{**condition_edge_record, "_distance": 0.01}]), embedder).query(
        "B类评定适用条件是什么？", top_k=1, debug=True
    )

    assert "# Conditions from source text" in result.rendered
    assert "适用条件" in result.rendered
    assert result.debug is not None
    assert result.debug["answer_plan"]["primary_view"] == "condition"


def test_procedure_view_query_focuses_primary_anchor_section(
    store: SQLiteStore,
    fixture_markdown: str,
    embedder: HashEmbeddingClient,
):
    standard, _, local_to_global = seed_measurand_graph(store, fixture_markdown)
    scope_chunk_row = next(chunk for chunk in store.list_chunks(standard.id) if chunk["section_id"].endswith("::1"))
    scope_chunk = Chunk(
        id=scope_chunk_row["id"],
        standard_id=scope_chunk_row["standard_id"],
        section_id=scope_chunk_row["section_id"],
        order_index=scope_chunk_row["order_index"],
        text=scope_chunk_row["text"],
        text_hash=scope_chunk_row["text_hash"],
        token_count=scope_chunk_row["token_count"],
    )
    scope_nodes = NodeExtraction.model_validate(
        {
            "section_id": scope_chunk.section_id,
            "chunk_id": scope_chunk.id,
            "nodes": [
                {
                    "local_id": "scope1",
                    "type": "operation",
                    "name": "核查测量不确定度评定适用范围",
                    "artifact_type": None,
                    "description": "核查测量不确定度评定是否适用于当前测量领域。",
                    "keywords": ["测量", "适用范围"],
                    "extra": {},
                    "evidence": "适用于各种准确度等级的测量领域。",
                    "section_id": scope_chunk.section_id,
                }
            ],
        }
    )
    scope_local_to_global = store.replace_extracted_nodes(scope_chunk, scope_nodes)
    procedure_record = next(
        record
        for record in store.embedding_records(standard_id=standard.id)
        if record["object_type"] == "view_query"
        and record["metadata"]["anchor_node_id"] == local_to_global["o1"]
        and record["metadata"]["view"] == "procedure"
        and record["text"] == "如何进行 说明被测量"
    )
    vectors = FixedSearchVectorStore(
        [
            {**procedure_record, "_distance": 0.01},
            {"object_type": "node", "object_id": scope_local_to_global["scope1"], "_distance": 0.02},
        ]
    )

    result = QueryService(store, vectors, embedder).query("如何说明被测量？", top_k=2, debug=True)

    assert result.debug is not None
    assert result.debug["answer_plan"]["primary_view"] == "procedure"
    assert result.debug["answer_plan"]["primary_anchor_id"] == local_to_global["o1"]
    assert result.debug["answer_plan"]["primary_section_id"].endswith("::3.1")
    assert result.debug["answer_plan"]["source"] == "view_query"
    assert "## jjf 3.1" in result.rendered
    assert "说明被测量" in result.rendered
    assert "检查并修正因测量条件改变导致的被测量偏差" in result.rendered
    assert "## jjf 1" not in result.rendered
    assert "核查测量不确定度评定适用范围" not in result.rendered


def test_operation_anchor_still_renders_procedure_view(
    store: SQLiteStore,
    fixture_markdown: str,
    embedder: HashEmbeddingClient,
):
    _, _, local_to_global = seed_measurand_graph(store, fixture_markdown)
    vectors = FixedSearchVectorStore(
        [
            {"object_type": "node", "object_id": local_to_global["o1"], "_distance": 0.01},
            {"object_type": "node", "object_id": local_to_global["o2"], "_distance": 0.04},
            {"object_type": "node", "object_id": local_to_global["c1"], "_distance": 0.20},
        ]
    )

    result = QueryService(store, vectors, embedder).query("如何说明被测量？", top_k=3, debug=True)

    assert "# Procedure from source text" in result.rendered
    assert "### Step 1. 说明被测量" in result.rendered
    assert result.debug is not None
    assert result.debug["answer_plan"]["primary_view"] == "procedure"


def test_query_returns_rendered_rich_cards_and_compact_sources(
    store: SQLiteStore,
    fixture_markdown: str,
    embedder: HashEmbeddingClient,
):
    standard, _, local_to_global = seed_b_type_graph(store, fixture_markdown)
    vectors = MemoryVectorStore()
    records = [record for record in store.embedding_records(standard_id=standard.id) if record["object_type"] != "view_query"]
    operation_record = next(record for record in records if record["object_id"] == local_to_global["n3"])
    vectors.upsert_records(records, embedder)
    result = QueryService(store, vectors, embedder).query("分布一致性核查怎么做？", top_k=8, debug=True)
    payload = result.to_dict()

    assert "分布一致性核查" in operation_record["text"]
    assert result.debug is not None
    assert local_to_global["n3"] in {node["id"] for node in result.debug["nodes"]}
    assert "# Procedure from source text" in payload["rendered"]
    assert "Procedure order:" in payload["rendered"]
    assert "## Step" in payload["rendered"]
    assert "Source text:" in payload["rendered"]
    assert "Notes:" in payload["rendered"]
    assert payload["rendered"].index("Source text:") < payload["rendered"].index("Notes:")
    assert "计算 B 类标准不确定度" in payload["rendered"]
    assert "purpose:" not in payload["rendered"]
    assert "inputs:" not in payload["rendered"]
    assert "checks:" not in payload["rendered"]
    assert "B 类标准不确定度 u_B 可由公式" in payload["rendered"]
    assert any(source["section_id"].endswith("::4.3.3") for source in payload["sources"])
    assert "text" not in payload["sources"][0]


def test_one_hop_same_as_expansion(store: SQLiteStore, fixture_markdown: str, embedder: HashEmbeddingClient):
    standard, chunk, local_to_global = seed_b_type_graph(store, fixture_markdown)
    store.insert_same_as_edges(
        standard.id,
        chunk.section_id,
        chunk.id,
        [
            SameAsCandidate(
                source_node_id=local_to_global["n3"],
                target_node_id=local_to_global["n1"],
                evidence="同属 B 类评定流程",
                description="linked for retrieval",
            )
        ],
    )
    vectors = MemoryVectorStore()
    vectors.upsert_records(store.embedding_records(standard_id=standard.id), embedder)
    rendered = QueryService(store, vectors, embedder).query("计算 B 类标准不确定度？", top_k=3).rendered

    assert "Same-as links:" not in rendered
    assert "确定区间半宽度 a" in rendered


def test_full_scope_definition_expands_same_as_source_chunks(
    store: SQLiteStore,
    embedder: HashEmbeddingClient,
):
    markdown = """# Example Standard

## 1 测量不确定度

测量不确定度是与测量结果相关联的参数。

## 2 VIM 不确定度

不确定度指根据所用到的信息，表征赋予被测量量值分散性的非负参数。
"""
    standard = parse_markdown_standard(markdown, source_path="same-as-dossier.md")
    chunks = create_section_chunks(standard.sections, markdown, chunk_token_size=5000)
    first_chunk = next(chunk for chunk in chunks if chunk.section_id.endswith("::1"))
    second_chunk = next(chunk for chunk in chunks if chunk.section_id.endswith("::2"))
    store.upsert_standard(standard)
    store.upsert_sections(standard.sections)
    store.upsert_chunks(chunks)
    first_ids = store.replace_extracted_nodes(
        first_chunk,
        NodeExtraction.model_validate(
            {
                "section_id": first_chunk.section_id,
                "chunk_id": first_chunk.id,
                "nodes": [
                    {
                        "local_id": "u1",
                        "type": "concept",
                        "name": "测量不确定度",
                        "artifact_type": None,
                        "description": "与测量结果相关联的参数。",
                        "keywords": ["测量不确定度"],
                        "extra": {},
                        "evidence": "测量不确定度是与测量结果相关联的参数。",
                        "section_id": first_chunk.section_id,
                    }
                ],
            }
        ),
    )
    second_ids = store.replace_extracted_nodes(
        second_chunk,
        NodeExtraction.model_validate(
            {
                "section_id": second_chunk.section_id,
                "chunk_id": second_chunk.id,
                "nodes": [
                    {
                        "local_id": "u2",
                        "type": "concept",
                        "name": "不确定度",
                        "artifact_type": None,
                        "description": "表征赋予被测量量值分散性的非负参数。",
                        "keywords": ["不确定度", "测量不确定度"],
                        "extra": {},
                        "evidence": "不确定度指根据所用到的信息，表征赋予被测量量值分散性的非负参数。",
                        "section_id": second_chunk.section_id,
                    }
                ],
            }
        ),
    )
    store.insert_same_as_edges(
        standard.id,
        first_chunk.section_id,
        first_chunk.id,
        [
            SameAsCandidate(
                source_node_id=first_ids["u1"],
                target_node_id=second_ids["u2"],
                evidence="同一概念的两处说明。",
                description="same concept",
            )
        ],
    )
    hit = {
        "object_type": "view_query",
        "object_id": f"view-query::{first_ids['u1']}::concept_definition::x",
        "standard_id": standard.id,
        "section_id": first_chunk.section_id,
        "text": "什么是 测量不确定度",
        "metadata": {"anchor_node_id": first_ids["u1"], "anchor_node_name": "测量不确定度", "anchor_node_type": "concept", "view": "concept_definition"},
        "_distance": 0.01,
    }

    result = QueryService(store, FixedSearchVectorStore([hit]), embedder).query("什么是测量不确定度？", top_k=1, scope="full", debug=True)

    assert "测量不确定度是与测量结果相关联的参数" in result.rendered
    assert "不确定度指根据所用到的信息" in result.rendered
    assert result.rendered.index("## 测量不确定度") < result.rendered.index("## 不确定度")
    assert {source["section_id"] for source in result.sources} == {first_chunk.section_id, second_chunk.section_id}
    assert result.debug is not None
    assert {chunk["section_id"] for chunk in result.debug["evidence_bundle"]["chunks"]} == {first_chunk.section_id, second_chunk.section_id}


def test_glossary_definition_expands_to_explanatory_section_summary(

    store: SQLiteStore,
    embedder: HashEmbeddingClient,
):
    markdown = """# Example Standard

## B.15 B 类评定

用不同于 A 类评定的方法对不确定度分量进行的评定。

## 2.5 不确定度分量的评定方法

注：不确定度一般由若干分量组成。其中一些分量可按 A 类评定，而另一些分量则可根据经验或其他信息按 B 类评定进行评定，并用标准偏差表示。
"""
    standard = parse_markdown_standard(markdown, source_path="glossary-expansion.md")
    chunks = create_section_chunks(standard.sections, markdown, chunk_token_size=5000)
    b_chunk = next(chunk for chunk in chunks if chunk.section_id.endswith("::B.15"))
    body_chunk = next(chunk for chunk in chunks if chunk.section_id.endswith("::2.5"))
    store.upsert_standard(standard)
    store.upsert_sections(standard.sections)
    store.upsert_chunks(chunks)
    b_ids = store.replace_extracted_nodes(
        b_chunk,
        NodeExtraction.model_validate(
            {
                "section_id": b_chunk.section_id,
                "chunk_id": b_chunk.id,
                "nodes": [
                    {
                        "local_id": "b",
                        "type": "concept",
                        "name": "B 类评定",
                        "artifact_type": None,
                        "description": "用不同于 A 类评定的方法对不确定度分量进行评定。",
                        "keywords": ["B类评定"],
                        "extra": {},
                        "evidence": "用不同于 A 类评定的方法对不确定度分量进行的评定。",
                        "section_id": b_chunk.section_id,
                    }
                ],
            }
        ),
    )
    store.replace_extracted_nodes(
        body_chunk,
        NodeExtraction.model_validate(
            {
                "section_id": body_chunk.section_id,
                "chunk_id": body_chunk.id,
                "nodes": [
                    {
                        "local_id": "method",
                        "type": "concept",
                        "name": "不确定度分量的评定方法",
                        "artifact_type": None,
                        "description": "说明 A 类与 B 类评定的原则。",
                        "keywords": ["B类评定"],
                        "extra": {},
                        "evidence": "按 B 类评定进行评定，并用标准偏差表示。",
                        "section_id": body_chunk.section_id,
                    }
                ],
            }
        ),
    )

    hit = {
        "object_type": "node",
        "object_id": b_ids["b"],
        "standard_id": standard.id,
        "section_id": b_chunk.section_id,
        "text": "B 类评定",
        "metadata": store.get_node(b_ids["b"]),
        "_distance": 0.01,
    }

    result = QueryService(store, FixedSearchVectorStore([hit]), embedder).query("如何进行B类评定", top_k=1, debug=True)

    assert result.debug is not None
    assert result.debug["answer_plan"]["primary_view"] == "section_summary"
    assert result.sources[0]["section_id"] == body_chunk.section_id
    assert "按 B 类评定进行评定" in result.rendered





def seed_unsupported_topic_with_unrelated_supported_view(store: SQLiteStore):
    markdown = """# Example Standard

## 1 B 类评定

B 类评定是用不同于 A 类评定的方法对测量不确定度分量进行的评定。

## 2 评定文件

当记录不完整时，应执行评定文件核查并补充缺失内容。
"""
    standard = parse_markdown_standard(markdown, source_path="topic-fallback.md")
    chunks = create_section_chunks(standard.sections, markdown, chunk_token_size=5000)
    b_chunk = next(chunk for chunk in chunks if chunk.section_id.endswith("::1"))
    file_chunk = next(chunk for chunk in chunks if chunk.section_id.endswith("::2"))
    store.upsert_standard(standard)
    store.upsert_sections(standard.sections)
    store.upsert_chunks(chunks)
    b_ids = store.replace_extracted_nodes(
        b_chunk,
        NodeExtraction.model_validate(
            {
                "section_id": b_chunk.section_id,
                "chunk_id": b_chunk.id,
                "nodes": [
                    {
                        "local_id": "b",
                        "type": "concept",
                        "name": "B 类评定",
                        "artifact_type": None,
                        "description": "用不同于 A 类评定的方法评定测量不确定度分量。",
                        "keywords": ["B 类评定"],
                        "extra": {},
                        "evidence": "B 类评定是用不同于 A 类评定的方法对测量不确定度分量进行的评定。",
                        "section_id": b_chunk.section_id,
                    }
                ],
            }
        ),
    )
    file_ids = store.replace_extracted_nodes(
        file_chunk,
        NodeExtraction.model_validate(
            {
                "section_id": file_chunk.section_id,
                "chunk_id": file_chunk.id,
                "nodes": [
                    {
                        "local_id": "op",
                        "type": "operation",
                        "name": "执行评定文件核查",
                        "artifact_type": None,
                        "description": "核查评定文件并补充缺失内容。",
                        "keywords": ["评定文件"],
                        "extra": {},
                        "evidence": "应执行评定文件核查并补充缺失内容。",
                        "section_id": file_chunk.section_id,
                    },
                    {
                        "local_id": "missing",
                        "type": "concept",
                        "name": "记录不完整",
                        "artifact_type": None,
                        "description": "记录内容存在缺失。",
                        "keywords": ["记录不完整"],
                        "extra": {},
                        "evidence": "当记录不完整时。",
                        "section_id": file_chunk.section_id,
                    },
                ],
            }
        ),
    )
    edges = EdgeExtraction.model_validate(
        {
            "section_id": file_chunk.section_id,
            "chunk_id": file_chunk.id,
            "edges": [
                {
                    "source": "op",
                    "target": "missing",
                    "edge_type": "applies_when",
                    "label": "适用条件",
                    "description": "评定文件核查适用于记录不完整时。",
                    "evidence": "当记录不完整时，应执行评定文件核查。",
                    "condition_text": "记录不完整时",
                    "modality": "when_needed",
                    "default_value": "",
                    "via": "",
                    "extra": {},
                }
            ],
        }
    )
    edges.validate_references({"op", "missing"})
    store.replace_extracted_edges(file_chunk, edges, file_ids)
    return standard, b_chunk, file_chunk, b_ids, file_ids


def test_unsupported_procedure_view_falls_back_inside_selected_topic(
    store: SQLiteStore,
    embedder: HashEmbeddingClient,
):
    standard, b_chunk, file_chunk, b_ids, file_ids = seed_unsupported_topic_with_unrelated_supported_view(store)
    b_id = b_ids["b"]
    unrelated_op_id = file_ids["op"]
    stale_procedure_hit = {
        "object_type": "view_query",
        "object_id": f"view-query::{b_id}::procedure::stale",
        "standard_id": standard.id,
        "section_id": b_chunk.section_id,
        "text": "如何进行 B 类评定",
        "metadata": {"anchor_node_id": b_id, "anchor_node_name": "B 类评定", "anchor_node_type": "concept", "view": "procedure"},
        "_distance": 0.01,
    }
    unrelated_procedure_hit = {
        "object_type": "view_query",
        "object_id": f"view-query::{unrelated_op_id}::procedure::x",
        "standard_id": standard.id,
        "section_id": file_chunk.section_id,
        "text": "如何进行 评定文件核查",
        "metadata": {"anchor_node_id": unrelated_op_id, "anchor_node_name": "执行评定文件核查", "anchor_node_type": "operation", "view": "procedure"},
        "_distance": 0.011,
    }

    result = QueryService(store, FixedSearchVectorStore([stale_procedure_hit, unrelated_procedure_hit]), embedder).query(
        "如何进行B类评定？", top_k=2, debug=True
    )

    assert result.debug is not None
    assert result.debug["answer_plan"]["primary_view"] == "concept_definition"
    assert result.debug["answer_plan"]["primary_anchor_id"] == b_id
    assert "B 类评定是用不同于 A 类评定的方法" in result.rendered
    assert "执行评定文件核查" not in result.rendered
    assert {source["section_id"] for source in result.sources} == {b_chunk.section_id}
    bundle = result.debug["evidence_bundle"]
    assert bundle["facet"]["resolved"] == "definition"
    assert bundle["primary_anchor_id"] == b_id
    assert {section["id"] for section in bundle["sections"]} == {b_chunk.section_id}
    assert {source["section_id"] for source in result.sources} == {chunk["section_id"] for chunk in bundle["chunks"]}


def test_unsupported_condition_view_falls_back_inside_selected_topic(
    store: SQLiteStore,
    embedder: HashEmbeddingClient,
):
    standard, b_chunk, file_chunk, b_ids, file_ids = seed_unsupported_topic_with_unrelated_supported_view(store)
    b_id = b_ids["b"]
    unrelated_op_id = file_ids["op"]
    stale_condition_hit = {
        "object_type": "view_query",
        "object_id": f"view-query::{b_id}::condition::stale",
        "standard_id": standard.id,
        "section_id": b_chunk.section_id,
        "text": "B 类评定 什么时候适用",
        "metadata": {"anchor_node_id": b_id, "anchor_node_name": "B 类评定", "anchor_node_type": "concept", "view": "condition"},
        "_distance": 0.01,
    }
    unrelated_condition_hit = {
        "object_type": "view_query",
        "object_id": f"view-query::{unrelated_op_id}::condition::x",
        "standard_id": standard.id,
        "section_id": file_chunk.section_id,
        "text": "评定文件核查 什么时候适用",
        "metadata": {"anchor_node_id": unrelated_op_id, "anchor_node_name": "执行评定文件核查", "anchor_node_type": "operation", "view": "condition"},
        "_distance": 0.011,
    }

    result = QueryService(store, FixedSearchVectorStore([stale_condition_hit, unrelated_condition_hit]), embedder).query(
        "B类评定什么时候适用？", top_k=2, debug=True
    )

    assert result.debug is not None
    assert result.debug["answer_plan"]["primary_view"] == "concept_definition"
    assert result.debug["answer_plan"]["primary_anchor_id"] == b_id
    assert "B 类评定是用不同于 A 类评定的方法" in result.rendered
    assert "执行评定文件核查" not in result.rendered
    assert {source["section_id"] for source in result.sources} == {b_chunk.section_id}
    bundle = result.debug["evidence_bundle"]
    assert bundle["facet"]["requested"] == "condition"
    assert bundle["facet"]["resolved"] == "definition"
    assert bundle["diagnostics"] == ["condition unsupported for selected topic"]
    assert {section["id"] for section in bundle["sections"]} == {b_chunk.section_id}


def test_real_topic_hit_outranks_nearby_synthetic_view_query(
    store: SQLiteStore,
    embedder: HashEmbeddingClient,
):
    standard, b_chunk, file_chunk, b_ids, file_ids = seed_unsupported_topic_with_unrelated_supported_view(store)
    b_id = b_ids["b"]
    unrelated_op_id = file_ids["op"]
    real_b_node_hit = {
        "object_type": "node",
        "object_id": b_id,
        "standard_id": standard.id,
        "section_id": b_chunk.section_id,
        "text": "B 类评定 用不同于 A 类评定的方法评定测量不确定度分量",
        "metadata": store.get_node(b_id),
        "_distance": 0.011,
    }
    unrelated_synthetic_hit = {
        "object_type": "view_query",
        "object_id": f"view-query::{unrelated_op_id}::procedure::x",
        "standard_id": standard.id,
        "section_id": file_chunk.section_id,
        "text": "如何进行 B 类评定",
        "metadata": {"anchor_node_id": unrelated_op_id, "anchor_node_name": "执行评定文件核查", "anchor_node_type": "operation", "view": "procedure"},
        "_distance": 0.009,
    }

    result = QueryService(store, FixedSearchVectorStore([unrelated_synthetic_hit, real_b_node_hit]), embedder).query(
        "B类评定", top_k=2, debug=True
    )

    assert result.debug is not None
    assert result.debug["answer_plan"]["primary_anchor_id"] == b_id
    assert "B 类评定是用不同于 A 类评定的方法" in result.rendered
    assert "执行评定文件核查" not in result.rendered


def test_dirty_edit_and_reindex_behavior(store: SQLiteStore, fixture_markdown: str, embedder: HashEmbeddingClient):
    standard, _, local_to_global = seed_b_type_graph(store, fixture_markdown)
    vectors = MemoryVectorStore()
    service = StandardRAG(store, vector_store=vectors, embedder=embedder)

    updated = service.update_node(
        local_to_global["n3"],
        {"description": "updated description", "keywords": ["updated", "u_B"], "extra": {"review": "edited extra"}},
        edited_by="tester",
    )
    assert updated["dirty"] == 1
    assert updated["keywords"] == ["updated", "u_B"]
    assert updated["extra"] == {"review": "edited extra"}
    assert store.dirty_objects()[0]["id"] == local_to_global["n3"]

    result = service.reindex_dirty()

    assert result == {"dirty_count": 1, "indexed_count": 23}
    stored_node = store.get_node(local_to_global["n3"])
    assert stored_node is not None
    assert stored_node["dirty"] == 0
    assert f"vector::node::{local_to_global['n3']}" in vectors.rows
    assert "edited extra" in vectors.rows[f"vector::node::{local_to_global['n3']}"]["text"]


def test_delete_standard_metadata_only_keeps_generated_entries(store: SQLiteStore, fixture_markdown: str, embedder: HashEmbeddingClient):
    standard, _, _ = seed_b_type_graph(store, fixture_markdown)
    vectors = MemoryVectorStore()
    vectors.upsert_records(store.embedding_records(standard_id=standard.id), embedder)
    service = StandardRAG(store, vector_store=vectors, embedder=embedder)

    result = service.delete_standard(standard.id, delete_generated_entries=False)

    assert result["deleted_generated_entries"] is False
    assert store.list_standards() == []
    assert len(store.list_sections(standard.id)) == 6
    assert store.list_nodes(standard_id=standard.id)
    assert vectors.rows


def test_delete_standard_with_generated_entries_removes_state_and_vectors(
    store: SQLiteStore,
    fixture_markdown: str,
    embedder: HashEmbeddingClient,
):
    standard, _, _ = seed_b_type_graph(store, fixture_markdown)
    vectors = MemoryVectorStore()
    vectors.upsert_records(store.embedding_records(standard_id=standard.id), embedder)
    service = StandardRAG(store, vector_store=vectors, embedder=embedder)

    result = service.delete_standard(standard.id, delete_generated_entries=True)

    assert result["deleted_generated_entries"] is True
    assert result["deleted"]["sections"] == 6
    assert store.list_standards() == []
    assert store.list_sections(standard.id) == []
    assert store.list_nodes(standard_id=standard.id) == []
    assert store.list_edges(standard_id=standard.id) == []
    assert vectors.rows == {}
