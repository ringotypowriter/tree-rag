from __future__ import annotations

import pytest
from pydantic import ValidationError

from standardrag.schemas import EdgeExtraction, NodeExtraction, parse_json_object


def test_parse_json_object_tolerates_fenced_preamble_and_trailing_commas():
    text = """
    模型说明：不要解析这里的 {not json}。

    ```JSON
    {
      "section_id": "section::s::1",
      "chunk_id": "chunk::s::1::0",
      "nodes": [
        {"local_id": "n1", "name": "测量不确定度",},
      ],
    }
    ```
    以上是结果。
    """

    parsed = parse_json_object(text)

    assert parsed["section_id"] == "section::s::1"
    assert parsed["nodes"][0]["name"] == "测量不确定度"


def test_parse_json_object_uses_balanced_object_with_braces_inside_strings():
    text = 'prefix {bad}\n{"description": "公式为 {x + y}", "ok": true}\n后缀 {bad again}'

    assert parse_json_object(text) == {"description": "公式为 {x + y}", "ok": True}


def test_parse_json_object_rejects_non_object_root():
    with pytest.raises(ValueError):
        parse_json_object('[{"not": "an object"}]')


def test_node_extraction_json_validation_accepts_only_semantic_nodes():
    extraction = NodeExtraction.model_validate(
        {
            "section_id": "section::s::3.1",
            "chunk_id": "chunk::s::3.1::0",
            "nodes": [
                {
                    "local_id": "n1",
                    "type": "concept",
                    "name": "被测量",
                    "artifact_type": None,
                    "description": "拟测量的量",
                    "keywords": ["measurand"],
                    "evidence": "拟测量的量",
                    "section_id": "section::s::3.1",
                }
            ],
        }
    )

    assert extraction.nodes[0].type == "concept"

    with pytest.raises(ValidationError):
        NodeExtraction.model_validate(
            {
                "section_id": "section::s::3.1",
                "chunk_id": "chunk::s::3.1::0",
                "nodes": [
                    {
                        "local_id": "n1",
                        "type": "flow",
                        "name": "bad",
                        "artifact_type": None,
                        "evidence": "bad",
                        "section_id": "section::s::3.1",
                    }
                ],
            }
        )


def test_node_extraction_accepts_extra_and_sparse_nodes():
    rich = NodeExtraction.model_validate(
        {
            "section_id": "section::s::4.3.3",
            "chunk_id": "chunk::s::4.3.3::0",
            "nodes": [
                {
                    "local_id": "n1",
                    "type": "operation",
                    "name": "B 类标准不确定度的评定",
                    "artifact_type": None,
                    "description": "根据区间半宽度和包含因子评定 B 类标准不确定度。",
                    "keywords": ["u_B", "B 类评定"],
                    "extra": {
                        "purpose": "把非统计来源的不确定度信息转换为标准不确定度。",
                        "inputs": ["区间半宽度 a", "包含因子 k"],
                        "outputs": ["B 类标准不确定度 u_B"],
                        "checks": ["分布一致性核查"],
                        "notes": ["k 由概率分布和要求的概率 p 确定"],
                    },
                    "evidence": "B 类标准不确定度 u_B 可由公式 u_B=a/k 得到",
                    "section_id": "section::s::4.3.3",
                },
                {
                    "local_id": "n2",
                    "type": "artifact",
                    "name": "u_B=a/k",
                    "artifact_type": "formula",
                    "description": "B 类标准不确定度公式。",
                    "keywords": ["B 类标准不确定度公式"],
                    "extra": {
                        "expression": "u_B=a/k",
                        "variables": ["u_B: B 类标准不确定度", "a: 区间半宽度", "k: 包含因子"],
                        "source_role": "计算依据",
                    },
                    "evidence": "u_B=a/k",
                    "section_id": "section::s::4.3.3",
                },
                {
                    "local_id": "n3",
                    "type": "concept",
                    "name": "包含因子",
                    "artifact_type": None,
                    "description": "公式中的因子。",
                    "keywords": ["k"],
                    "extra": {
                        "definition": "由区间半宽度得到标准不确定度时使用的因子。",
                        "symbols": ["k"],
                        "role": "公式除数",
                        "constraints": ["由概率分布和要求的概率 p 确定"],
                    },
                    "evidence": "k 为包含因子",
                    "section_id": "section::s::4.3.3",
                },
            ],
        }
    )
    sparse = NodeExtraction.model_validate(
        {
            "section_id": "section::s::5",
            "chunk_id": "chunk::s::5::0",
            "nodes": [
                {
                    "local_id": "n1",
                    "type": "operation",
                    "name": "报告测量结果",
                    "artifact_type": None,
                    "description": "",
                    "keywords": [],
                    "evidence": "报告测量结果",
                    "section_id": "section::s::5",
                }
            ],
        }
    )

    assert rich.nodes[0].extra["inputs"] == ["区间半宽度 a", "包含因子 k"]
    assert rich.nodes[1].extra["expression"] == "u_B=a/k"
    assert rich.nodes[2].extra["symbols"] == ["k"]
    assert sparse.nodes[0].extra == {}


def test_edge_extraction_json_validation_enforces_enum_and_existing_node_refs():
    extraction = EdgeExtraction.model_validate(
        {
            "section_id": "section::s::4.3.3",
            "chunk_id": "chunk::s::4.3.3::0",
            "edges": [
                {
                    "source": "n1",
                    "target": "n2",
                    "edge_type": "uses",
                    "label": "uses",
                    "description": "",
                    "evidence": "根据概率分布和要求的概率 p 确定 k",
                    "condition_text": "",
                    "modality": "none",
                    "default_value": "",
                    "via": "",
                    "extra": {"relation_detail": "k 是公式执行所需输入"},
                }
            ],
        }
    )
    extraction.validate_references({"n1", "n2"})
    assert extraction.edges[0].extra == {"relation_detail": "k 是公式执行所需输入"}

    with pytest.raises(ValidationError):
        EdgeExtraction.model_validate(
            {
                "section_id": "section::s::4.3.3",
                "chunk_id": "chunk::s::4.3.3::0",
                "edges": [
                    {
                        "source": "n1",
                        "target": "n2",
                        "edge_type": "freeform_relation",
                        "evidence": "bad",
                    }
                ],
            }
        )
    with pytest.raises(ValueError):
        extraction.validate_references({"n1"})
