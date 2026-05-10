from __future__ import annotations

from standardrag.db import SQLiteStore


def validate_graph(store: SQLiteStore, standard_id: str) -> list[str]:
    errors: list[str] = []
    standards = {standard["id"] for standard in store.list_standards()}
    sections = {section["id"]: section for section in store.list_sections(standard_id)}
    chunks = {chunk["id"]: chunk for chunk in store.list_chunks(standard_id=standard_id)}
    nodes = {node["id"]: node for node in store.list_nodes(standard_id=standard_id)}
    edges = store.list_edges(standard_id=standard_id)

    if standard_id not in standards:
        errors.append(f"standard missing: {standard_id}")

    for section in sections.values():
        if section["standard_id"] not in standards:
            errors.append(f"section has missing standard: {section['id']}")
        if section["parent_id"] and section["parent_id"] not in sections:
            errors.append(f"section has missing parent: {section['id']} -> {section['parent_id']}")

    for chunk in chunks.values():
        if chunk["section_id"] not in sections:
            errors.append(f"chunk has missing section: {chunk['id']} -> {chunk['section_id']}")
        if chunk["standard_id"] != standard_id:
            errors.append(f"chunk has wrong standard: {chunk['id']}")
        section = sections.get(chunk["section_id"])
        if section and "[section]" in chunk["text"] and section["number"] not in chunk["text"].splitlines()[0]:
            errors.append(f"chunk header does not preserve section identity: {chunk['id']}")

    connected_nodes: set[str] = set()
    endpoint_ids = set(nodes) | set(sections) | standards
    for edge in edges:
        if edge["source_id"] not in endpoint_ids:
            errors.append(f"edge has missing source: {edge['id']} -> {edge['source_id']}")
        if edge["target_id"] not in endpoint_ids:
            errors.append(f"edge has missing target: {edge['id']} -> {edge['target_id']}")
        if not edge["evidence"] and edge["source"] not in {"deterministic", "manual"}:
            errors.append(f"edge missing evidence: {edge['id']}")
        if edge["source_id"] in nodes:
            connected_nodes.add(edge["source_id"])
        if edge["target_id"] in nodes:
            connected_nodes.add(edge["target_id"])

    for node in nodes.values():
        if node["section_id"] not in sections:
            errors.append(f"node has missing section: {node['id']} -> {node['section_id']}")
        if node["chunk_id"] and node["chunk_id"] not in chunks:
            errors.append(f"node has missing chunk: {node['id']} -> {node['chunk_id']}")
        if not node["evidence"] and node["source"] != "manual":
            errors.append(f"node missing evidence: {node['id']}")
        if node["id"] not in connected_nodes:
            errors.append(f"orphan semantic node: {node['id']}")

    return errors
