from __future__ import annotations

from pathlib import Path

from standardrag.db import SQLiteStore
from standardrag.documents import ParsedSection, ParsedStandard
from standardrag.ids import section_id
from standardrag.service import StandardRAG


def test_tree_query_graph_includes_ancestor_chain_and_hit_nodes(tmp_path: Path):
    store = SQLiteStore(tmp_path / "db.sqlite")
    store.init_db()

    std_id = "standard::EXAMPLE"
    store.upsert_standard(ParsedStandard(id=std_id, title="Example", source_path="", sections=[]))

    s1 = ParsedSection(
        id=section_id(std_id, "1"),
        standard_id=std_id,
        parent_id=None,
        number="1",
        title="Chapter",
        level=1,
        order_index=1,
        text="chapter text",
    )
    s11 = ParsedSection(
        id=section_id(std_id, "1.1"),
        standard_id=std_id,
        parent_id=s1.id,
        number="1.1",
        title="Section",
        level=2,
        order_index=2,
        text="section text",
    )
    s111 = ParsedSection(
        id=section_id(std_id, "1.1.1"),
        standard_id=std_id,
        parent_id=s11.id,
        number="1.1.1",
        title="Leaf",
        level=3,
        order_index=3,
        text="leaf text",
    )

    store.upsert_sections([s1, s11, s111])

    rag = StandardRAG(store)
    standards = rag.list_standards()

    hits = [
        {
            "chunk_id": "chunk::EXAMPLE::1.1.1::0",
            "standard_id": std_id,
            "section_id": s111.id,
            "section_number": s111.number,
            "section_title": s111.title,
            "distance": 0.12,
            "text": "some chunk text",
            "source": "seed",
        }
    ]

    import standardrag.ui as ui

    nodes, edges = ui._tree_query_graph(rag, hits, standards, compact_labels=True)

    node_ids = {node["id"] for node in nodes}
    assert f"tree::standard::{std_id}" in node_ids
    assert f"tree::section::{s1.id}" in node_ids
    assert f"tree::section::{s11.id}" in node_ids
    assert f"tree::section::{s111.id}" in node_ids

    hit_node_id = f"tree::hit::{hits[0]['chunk_id']}"
    assert hit_node_id in node_ids

    edge_pairs = {(edge["source_id"], edge["target_id"], edge["edge_type"]) for edge in edges}
    assert (f"tree::standard::{std_id}", f"tree::section::{s1.id}", "contains") in edge_pairs
    assert (f"tree::section::{s1.id}", f"tree::section::{s11.id}", "contains") in edge_pairs
    assert (f"tree::section::{s11.id}", f"tree::section::{s111.id}", "contains") in edge_pairs
    assert (f"tree::section::{s111.id}", hit_node_id, "hit") in edge_pairs
