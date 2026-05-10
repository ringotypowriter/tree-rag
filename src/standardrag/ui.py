from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, cast

import httpx
import streamlit as st
from pyvis.network import Network
from streamlit.components.v1 import html

from standardrag.query import EvidenceScope
from standardrag.service import StandardRAG
from standardrag.tree_query import TreeQueryService


def _shorten(text: str, max_chars: int) -> str:
    value = (text or "").strip().replace("\n", " ")
    if len(value) <= max_chars:
        return value
    return value[: max(0, max_chars - 1)].rstrip() + "…"


@st.cache_resource
def service() -> StandardRAG:
    rag = StandardRAG.from_env(require_clients=False)
    rag.init_db()
    return rag


def main() -> None:
    st.set_page_config(page_title="StandardRAG", layout="wide")
    _inject_css()
    rag = service()
    standards = rag.list_standards()
    selected_standard = _standard_selector(standards)

    tabs = st.tabs(["Standards", "Sections", "Graph", "Tree Query", "Query", "Extraction"])
    with tabs[0]:
        _standards_view(rag, standards)
    with tabs[1]:
        _sections_view(rag, selected_standard)
    with tabs[2]:
        _graph_view(rag, selected_standard)
    with tabs[3]:
        _tree_query_view(rag, standards)
    with tabs[4]:
        _query_view(rag)
    with tabs[5]:
        _extraction_view(rag, selected_standard)


def _streamlit_css() -> str:
    return """
<style>
[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] {
    align-items: center;
    min-height: 4.25rem;
    overflow: hidden;
    position: relative;
}

[data-testid="stFileUploader"] input[type="file"],
[data-testid="stFileUploaderDropzone"] input[type="file"] {
    appearance: none !important;
    -webkit-appearance: none !important;
    position: absolute !important;
    inset: 0 !important;
    width: 100% !important;
    height: 100% !important;
    opacity: 0 !important;
    color: transparent !important;
    font-size: 0 !important;
    cursor: pointer !important;
    z-index: 3 !important;
}

[data-testid="stFileUploader"] input[type="file"]::file-selector-button,
[data-testid="stFileUploader"] input[type="file"]::-webkit-file-upload-button,
[data-testid="stFileUploaderDropzone"] input[type="file"]::file-selector-button,
[data-testid="stFileUploaderDropzone"] input[type="file"]::-webkit-file-upload-button {
    display: none !important;
    visibility: hidden !important;
    width: 0 !important;
    padding: 0 !important;
    margin: 0 !important;
    border: 0 !important;
    color: transparent !important;
    background: transparent !important;
    font-size: 0 !important;
}

[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] button {
    position: relative;
    min-width: 9rem;
    overflow: hidden;
    white-space: nowrap;
    color: transparent !important;
}

[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] button * {
    color: transparent !important;
    font-size: 0 !important;
}

[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] button::after {
    content: "Upload";
    position: absolute;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #31333f;
}

[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] small {
    white-space: nowrap;
}
</style>
"""


def _inject_css() -> None:
    st.markdown(_streamlit_css(), unsafe_allow_html=True)


def _api_base_url() -> str | None:
    value = os.environ.get("STANDARDRAG_API_URL", "").strip()
    return value.rstrip("/") if value else None


def _response_json(response: httpx.Response) -> dict[str, Any] | list[dict[str, Any]]:
    try:
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = response.text
        raise RuntimeError(detail or str(exc)) from exc
    return response.json()


def _ingest_upload(rag: StandardRAG, filename: str, content: bytes, options: dict[str, Any]) -> dict[str, Any]:
    api_base_url = _api_base_url()
    if api_base_url is None:
        return rag.ingest_uploaded_markdown(filename, content, **options).__dict__
    response = httpx.post(
        f"{api_base_url}/ingest/upload",
        params=options,
        files={"file": (filename, content, "text/markdown")},
        timeout=None,
    )
    result = _response_json(response)
    if not isinstance(result, dict):
        raise RuntimeError("Unexpected ingest upload response.")
    return result


def _ingest_path(rag: StandardRAG, path: str, options: dict[str, Any]) -> dict[str, Any]:
    api_base_url = _api_base_url()
    if api_base_url is None:
        return rag.ingest_file(Path(path), **options).__dict__
    response = httpx.post(f"{api_base_url}/ingest", json={"path": path, **options}, timeout=None)
    result = _response_json(response)
    if not isinstance(result, dict):
        raise RuntimeError("Unexpected ingest response.")
    return result


def _delete_standard(
    rag: StandardRAG,
    standard_id: str,
    *,
    delete_generated_entries: bool,
    delete_source_file: bool,
) -> dict[str, Any]:
    api_base_url = _api_base_url()
    if api_base_url is None:
        return rag.delete_standard(
            standard_id,
            delete_generated_entries=delete_generated_entries,
            delete_source_file=delete_source_file,
        )
    response = httpx.delete(
        f"{api_base_url}/standards/{standard_id}",
        params={
            "delete_generated_entries": delete_generated_entries,
            "delete_source_file": delete_source_file,
        },
        timeout=None,
    )
    result = _response_json(response)
    if not isinstance(result, dict):
        raise RuntimeError("Unexpected delete response.")
    return result


def _reindex_standard(rag: StandardRAG, standard_id: str) -> dict[str, Any]:
    api_base_url = _api_base_url()
    if api_base_url is None:
        return rag.reindex_standard(standard_id)
    response = httpx.post(f"{api_base_url}/standards/{standard_id}/reindex", timeout=None)
    result = _response_json(response)
    if not isinstance(result, dict):
        raise RuntimeError("Unexpected reindex response.")
    return result


def _standard_selector(standards: list[dict]) -> str | None:
    if not standards:
        return None
    labels = {f"{standard['title']} ({standard['id']})": standard["id"] for standard in standards}
    selected = st.sidebar.selectbox("Standard", list(labels))
    return labels[selected]


def _ingest_options(prefix: str) -> dict[str, Any]:
    st.caption("Ingest options")
    col_a, col_b = st.columns(2)
    with col_a:
        global_stitching = st.checkbox("Run global procedure stitching", value=True, key=f"{prefix}_global_stitching")
        replace_existing = st.checkbox("Replace existing standard", value=False, key=f"{prefix}_replace_existing")
    with col_b:
        extract_workers = st.number_input("Extract workers", min_value=1, max_value=16, value=4, step=1, key=f"{prefix}_workers")
        chunk_max_chars = st.number_input("Chunk max chars", min_value=500, max_value=6000, value=1800, step=100, key=f"{prefix}_chunk_max_chars")
    st.caption("If global stitching overflows, disable it here and ingest the local graph first.")
    return {
        "global_stitching": global_stitching,
        "replace_existing": replace_existing,
        "extract_workers": int(extract_workers),
        "chunk_max_chars": int(chunk_max_chars),
    }


def _standards_view(rag: StandardRAG, standards: list[dict]) -> None:
    st.subheader("Ingest management")
    status_rows = rag.ingest_status()
    if status_rows:
        st.dataframe(_status_table(status_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No standards indexed yet.")
    upload_tab, path_tab, reindex_tab, delete_tab = st.tabs(["Upload", "Path", "Reindex vectors", "Delete"])
    with upload_tab:
        uploaded = st.file_uploader("Markdown", type=["md", "markdown"])
        upload_options = _ingest_options("upload")
        submitted = st.button("Ingest upload", disabled=uploaded is None)
        if submitted and uploaded is not None:
            with st.spinner("Ingesting"):
                try:
                    result = _ingest_upload(rag, uploaded.name, uploaded.getvalue(), upload_options)
                    st.json(result)
                    st.cache_resource.clear()
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))
    with path_tab:
        with st.form("ingest_path"):
            path = st.text_input("Markdown path", placeholder="/path/to/standard.md")
            path_options = _ingest_options("path")
            submitted = st.form_submit_button("Ingest path")
            if submitted:
                path_value = path.strip()
                if not path_value:
                    st.error("Enter a Markdown file path.")
                else:
                    with st.spinner("Ingesting"):
                        try:
                            result = _ingest_path(rag, path_value, path_options)
                            st.json(result)
                            st.cache_resource.clear()
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))
    with reindex_tab:
        if not standards:
            st.info("No indexed standard selected.")
        else:
            labels = {f"{standard['title']} ({standard['id']})": standard["id"] for standard in standards}
            selected = st.selectbox("Standard", list(labels), key="reindex_standard_select")
            st.caption("Rebuilds vector records from the existing graph. This does not rerun extraction or global stitching.")
            if st.button("Reindex vectors"):
                with st.spinner("Reindexing vectors"):
                    try:
                        result = _reindex_standard(rag, labels[selected])
                        st.json(result)
                        st.cache_resource.clear()
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))
    with delete_tab:
        if not standards:
            st.info("No indexed standard selected.")
            return
        labels = {f"{standard['title']} ({standard['id']})": standard["id"] for standard in standards}
        selected = st.selectbox("Standard", list(labels), key="delete_standard_select")
        delete_generated = st.checkbox("Delete generated entries", value=True)
        delete_source_file = st.checkbox("Delete saved source file", value=False)
        if st.button("Delete standard"):
            try:
                result = _delete_standard(
                    rag,
                    labels[selected],
                    delete_generated_entries=delete_generated,
                    delete_source_file=delete_source_file,
                )
                st.json(result)
                st.cache_resource.clear()
                st.rerun()
            except Exception as exc:
                st.error(str(exc))


def _status_table(status_rows: list[dict]) -> list[dict]:
    rows = []
    for row in status_rows:
        job_counts = row["job_counts"]
        rows.append(
            {
                "title": row["title"],
                "id": row["id"],
                "sections": row["section_count"],
                "chunks": row["chunk_count"],
                "nodes": row["node_count"],
                "edges": row["edge_count"],
                "jobs": ", ".join(f"{key}:{value}" for key, value in sorted(job_counts.items())),
                "source": row["source_path"],
                "updated_at": row["updated_at"],
            }
        )
    return rows


def _sections_view(rag: StandardRAG, standard_id: str | None) -> None:
    if standard_id is None:
        st.info("Index a standard first.")
        return
    sections = rag.list_sections(standard_id)
    left, right = st.columns([1, 2])
    with left:
        labels = {f"{section['number']} {section['title']}": section["id"] for section in sections}
        selected = st.radio("Sections", list(labels), label_visibility="collapsed") if labels else None
    with right:
        if selected:
            section = rag.store.get_section(labels[selected])
            if section is None:
                st.error("Section not found.")
                return
            st.markdown(f"### {section['number']} {section['title']}")
            st.text_area("Text", section["text"], height=420, disabled=True)
            chunks = rag.store.list_chunks(section_id=section["id"])
            st.dataframe(
                [{"id": chunk["id"], "tokens": chunk["token_count"], "preview": chunk["text"][:160]} for chunk in chunks],
                use_container_width=True,
                hide_index=True,
            )


def _graph_view(rag: StandardRAG, standard_id: str | None) -> None:
    if standard_id is None:
        st.info("Index a standard first.")
        return
    filters, graph_mode = _graph_filters(rag, standard_id)
    graph = rag.graph(**filters, graph_mode=graph_mode)
    html(_pyvis_html(graph["nodes"], graph["edges"], graph_mode=graph_mode), height=720, scrolling=True)
    dirty_count = len(rag.store.dirty_objects())
    semantic_nodes = [node for node in graph["nodes"] if node.get("kind") != "display"]
    cols = st.columns([1, 1, 1])
    cols[0].metric("Semantic leaves", len(semantic_nodes))
    cols[1].metric("Edges", len(graph["edges"]))
    cols[2].metric("Dirty edits", dirty_count)
    if st.button("Reindex dirty objects", disabled=dirty_count == 0):
        st.json(rag.reindex_dirty())
    editor_tabs = st.tabs(["Node editor", "Edge editor"])
    with editor_tabs[0]:
        _node_editor(rag, standard_id, semantic_nodes)
    with editor_tabs[1]:
        _edge_editor(rag, standard_id, semantic_nodes, [edge for edge in graph["edges"] if edge.get("kind") != "display"])


def _graph_filters(rag: StandardRAG, standard_id: str) -> tuple[dict, str]:
    sections = rag.list_sections(standard_id)
    section_labels = {"All sections": None}
    section_labels.update({f"{section['number']} {section['title']}": section["id"] for section in sections})
    col1, col2, col3, col4, col5 = st.columns([1.2, 1, 1, 1.2, 1.4])
    section_label = col1.selectbox("Section", list(section_labels))
    node_type = col2.selectbox("Node type", ["", "concept", "operation", "artifact"])
    edge_type = col3.selectbox(
        "Edge type",
        ["", "contains", "defines", "relates_to", "same_as", "uses", "produces", "transforms_to", "precedes", "applies_when", "requires", "defaults_to", "evidenced_by", "references"],
    )
    query = col4.text_input("Search")
    mode_label = col5.selectbox("View", ["World tree", "Hybrid world tree", "Semantic graph"])
    graph_mode = {"World tree": "world_tree", "Hybrid world tree": "hybrid", "Semantic graph": "semantic"}[mode_label]
    return {
        "standard_id": standard_id,
        "section_id": section_labels[section_label],
        "node_type": node_type or None,
        "edge_type": edge_type or None,
        "query": query or None,
    }, graph_mode


def _pyvis_html(nodes: list[dict], edges: list[dict], *, graph_mode: str) -> str:
    net = Network(height="700px", width="100%", directed=True, notebook=False)
    colors = {
        "standard": "#9467bd",
        "section": "#8c8c8c",
        "concept": "#4c78a8",
        "operation": "#f58518",
        "artifact": "#54a24b",
        "tree_standard": "#9467bd",
        "tree_section": "#9e9e9e",
        "tree_seed": "#e45756",
        "tree_neighbor": "#54a24b",
        "tree_ancestor": "#4c78a8",
        "tree_hit": "#bdbdbd",
        "tree_chunk": "#bdbdbd",
    }
    for node in nodes:
        missing_evidence = not node.get("evidence") and node.get("kind") != "display"
        full_name = str(node.get("name") or "")
        net.add_node(
            node["id"],
            label=_shorten(full_name, 42),
            title=(
                f"{node.get('kind', 'semantic')}:{node['type']} | {node['id']}"
                + ("\n\n" + full_name if full_name else "")
            ),
            color="#d62728" if missing_evidence else colors.get(node["type"], "#999999"),
            size=26 if node.get("display_type") == "standard" else 20 if node.get("display_type") == "section" else 15,
        )
    node_ids = {node["id"] for node in nodes}
    for edge in edges:
        if edge.get("source_id") in node_ids and edge.get("target_id") in node_ids:
            net.add_edge(
                edge["source_id"],
                edge["target_id"],
                label="" if edge.get("kind") == "display" else str(edge.get("edge_type") or ""),
                title=str(edge.get("description") or edge.get("evidence") or ""),
                dashes=edge.get("kind") == "display",
            )

    if graph_mode in {"tree_browse", "tree_query"}:
        # Tree views: force-directed layout (spread out), but keep it stable for screenshots.
        net.set_options(
            json.dumps(
                {
                    "layout": {"improvedLayout": True},
                    "physics": {
                        "enabled": True,
                        "solver": "barnesHut",
                        "barnesHut": {
                            "gravitationalConstant": -12000,
                            "centralGravity": 0.18,
                            "springLength": 240,
                            "springConstant": 0.04,
                            "damping": 0.7,
                            "avoidOverlap": 0.35,
                        },
                        "stabilization": {"enabled": True, "iterations": 220, "updateInterval": 25},
                    },
                    "edges": {"smooth": {"type": "dynamic"}},
                }
            )
        )
    elif graph_mode == "world_tree":
        # World tree: hierarchical layout.
        net.set_options(
            json.dumps(
                {
                    "layout": {
                        "hierarchical": {
                            "enabled": True,
                            "direction": "UD",
                            "sortMethod": "directed",
                            "nodeSpacing": 220,
                            "levelSeparation": 180,
                        }
                    },
                    "physics": {"enabled": False},
                    "edges": {
                        "smooth": {
                            "type": "cubicBezier",
                            "forceDirection": "vertical",
                            "roundness": 0.35,
                        }
                    },
                }
            )
        )
    else:
        net.repulsion(node_distance=240, central_gravity=0.08, spring_length=260, spring_strength=0.025)

    return net.generate_html(notebook=False)


def _tree_query_view(rag: StandardRAG, standards: list[dict]) -> None:
    if not standards:
        st.info("Index a standard first.")
        return
    st.subheader("Tree")

    mode = cast(str, st.radio("Mode", ["Browse tree", "Query tree"], horizontal=True, key="tree_mode"))

    if mode == "Browse tree":
        standard_labels = {f"{s['title']} ({s['id']})": s["id"] for s in standards}
    else:
        standard_labels = {"All standards": ""}
        standard_labels.update({f"{s['title']} ({s['id']})": s["id"] for s in standards})

    selected_label = st.selectbox("Standard", list(standard_labels), key="tree_standard")
    standard_id = standard_labels[selected_label] or None

    compact_labels = st.checkbox("Compact labels (number only)", value=True, key="tree_compact_labels")

    if mode == "Browse tree":
        if standard_id is None:
            st.info("Pick a specific standard to browse.")
            return

        sections = rag.list_sections(standard_id)
        focus_labels = {"Full standard": ""}
        focus_labels.update(
            {
                f"{sec.get('number','')} {_shorten(str(sec.get('title') or ''), 36)}".strip(): str(sec.get("id") or "")
                for sec in sections
                if sec.get("id")
            }
        )
        focus_label = st.selectbox("Focus section", list(focus_labels), key="tree_browse_focus")
        focus_section_id = focus_labels[focus_label] or None
        max_depth = st.slider("Max depth", min_value=1, max_value=6, value=4, key="tree_browse_depth")

        show_chunks = st.checkbox("Show chunks", value=True, key="tree_browse_show_chunks")
        max_chunks = st.number_input("Max chunks", min_value=10, max_value=500, value=80, step=10, key="tree_browse_max_chunks")

        nodes, edges = _tree_browse_graph(
            rag,
            standard_id,
            include_chunks=show_chunks,
            max_chunks=int(max_chunks),
            focus_section_id=focus_section_id,
            max_depth=int(max_depth),
            compact_labels=bool(compact_labels),
        )
        html(_pyvis_html(nodes, edges, graph_mode="tree_browse"), height=720, scrolling=True)
        return


    # Query mode
    question = st.text_input("Question", "B 类标准不确定度如何评定？", key="tree_query_question")

    col1, col2, col3, col4, col5 = st.columns([1, 1, 1, 1, 1.2])
    top_k = col1.slider("Top K", min_value=1, max_value=20, value=8, key="tree_query_top_k")
    expand = col2.checkbox("Expand", value=True, key="tree_query_expand")
    neighbor_hops = col3.number_input("Neighbor hops", min_value=0, max_value=6, value=2, step=1, key="tree_query_neighbor_hops")
    sibling_full_threshold = col4.number_input(
        "Sibling full threshold",
        min_value=1,
        max_value=50,
        value=7,
        step=1,
        key="tree_query_sibling_full_threshold",
    )
    up_hops = col5.number_input("Up hops", min_value=0, max_value=8, value=2, step=1, key="tree_query_up_hops")

    expansion_token_budget = st.number_input(
        "Expansion token budget",
        min_value=0,
        max_value=20000,
        value=1500,
        step=100,
        key="tree_query_expansion_token_budget",
    )

    if st.button("Run tree query", key="tree_query_run"):
        with st.spinner("Querying"):
            try:
                result = _run_tree_query(
                    rag,
                    question,
                    standard_id=standard_id,
                    top_k=int(top_k),
                    expand=bool(expand),
                    neighbor_hops=int(neighbor_hops),
                    sibling_full_threshold=int(sibling_full_threshold),
                    up_hops=int(up_hops),
                    expansion_token_budget=int(expansion_token_budget),
                )
                st.session_state["tree_query_result"] = result
            except Exception as exc:
                st.error(str(exc))
                st.session_state.pop("tree_query_result", None)

    result = cast(dict[str, Any] | None, st.session_state.get("tree_query_result"))
    if not result:
        return

    hits = cast(list[dict[str, Any]], result.get("hits") or [])
    if not hits:
        st.info("No hits.")
        return

    st.dataframe(
        [
            {
                "rank": idx + 1,
                "section": " ".join(
                    part
                    for part in [str(hit.get("section_number") or ""), str(hit.get("section_title") or "")]
                    if part.strip()
                ).strip(),
                "source": hit.get("source"),
                "distance": float(hit.get("distance") or 0.0),
                "preview": str(hit.get("text") or "")[:140].replace("\n", " "),
            }
            for idx, hit in enumerate(hits)
        ],
        use_container_width=True,
        hide_index=True,
    )

    nodes, edges = _tree_query_graph(rag, hits, standards, compact_labels=bool(compact_labels))
    html(_pyvis_html(nodes, edges, graph_mode="tree_query"), height=720, scrolling=True)

    with st.expander("Hit text"):
        for idx, hit in enumerate(hits[:12]):
            section_label = " ".join(
                part
                for part in [str(hit.get("section_number") or ""), str(hit.get("section_title") or "")]
                if part.strip()
            ).strip()
            st.markdown(
                f"**#{idx + 1} {section_label}**  \\nsource={hit.get('source')} distance={float(hit.get('distance') or 0.0):.4f}"
            )
            st.text(str(hit.get("text") or "")[:1200])




def _run_tree_query(
    rag: StandardRAG,
    question: str,
    *,
    standard_id: str | None,
    top_k: int,
    expand: bool,
    neighbor_hops: int,
    sibling_full_threshold: int,
    up_hops: int,
    expansion_token_budget: int,
) -> dict[str, Any]:
    rag.ensure_runtime_clients(require_llm=False)
    if rag.vector_store is None or rag.embedder is None:
        raise RuntimeError("embedding clients were not initialized")
    rag.store.init_db()
    return TreeQueryService(rag.store, rag.vector_store, rag.embedder).query(
        question,
        standard_id=standard_id,
        top_k=top_k,
        expand=expand,
        neighbor_hops=neighbor_hops,
        sibling_full_threshold=sibling_full_threshold,
        up_hops=up_hops,
        expansion_token_budget=expansion_token_budget,
    ).to_dict()


def _tree_query_graph(
    rag: StandardRAG,
    hits: list[dict[str, Any]],
    standards: list[dict],
    *,
    compact_labels: bool,
) -> tuple[list[dict], list[dict]]:
    standards_by_id = {str(s.get("id") or ""): s for s in standards}

    standard_ids = {str(hit.get("standard_id") or "") for hit in hits if hit.get("standard_id")}
    sections_by_standard: dict[str, dict[str, dict[str, Any]]] = {}
    for sid in standard_ids:
        sections = rag.list_sections(sid)
        sections_by_standard[sid] = {str(sec.get("id") or ""): sec for sec in sections}

    included_sections: set[str] = set()
    for hit in hits:
        sid = str(hit.get("standard_id") or "")
        sec_id = str(hit.get("section_id") or "")
        if not sid or not sec_id:
            continue
        lookup = sections_by_standard.get(sid) or {}
        current = sec_id
        hops = 0
        while current and current not in included_sections and hops < 64:
            included_sections.add(current)
            parent_id = lookup.get(current, {}).get("parent_id")
            current = str(parent_id) if parent_id else ""
            hops += 1

    # Section nodes
    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    for sid in sorted(standard_ids):
        standard = standards_by_id.get(sid) or {"id": sid, "title": sid}
        nodes.append(
            {
                "id": f"tree::standard::{sid}",
                "name": str(standard.get("title") or sid),
                "type": "tree_standard",
                "kind": "tree",
                "display_type": "standard",
                "evidence": " ",
            }
        )

        lookup = sections_by_standard.get(sid) or {}
        for sec_id in [sec for sec in lookup.keys() if sec in included_sections]:
            sec = lookup.get(sec_id) or {}
            number = str(sec.get("number") or "").strip()
            title = str(sec.get("title") or "").strip()
            if compact_labels and number:
                label = number
            else:
                label = " ".join(part for part in [number, _shorten(title, 30)] if part).strip() or sec_id
            nodes.append(
                {
                    "id": f"tree::section::{sec_id}",
                    "name": label,
                    "type": "tree_section",
                    "kind": "tree",
                    "display_type": "section",
                    "evidence": " ",
                }
            )

        for sec_id in [sec for sec in lookup.keys() if sec in included_sections]:
            sec = lookup.get(sec_id) or {}
            parent_id = str(sec.get("parent_id") or "")
            source_id = f"tree::section::{parent_id}" if parent_id and parent_id in included_sections else f"tree::standard::{sid}"
            edges.append(
                {
                    "id": f"tree::edge::{source_id}::{sec_id}::contains",
                    "source_id": source_id,
                    "target_id": f"tree::section::{sec_id}",
                    "edge_type": "contains",
                    "label": "contains",
                    "description": "section",
                    "evidence": "",
                    "kind": "tree",
                }
            )

    # Chunk/context nodes for the actual hits.
    for idx, hit in enumerate(hits[:48]):
        sid = str(hit.get("standard_id") or "")
        sec_id = str(hit.get("section_id") or "")
        chunk_id = str(hit.get("chunk_id") or "")
        source = str(hit.get("source") or "")
        if not sid or not sec_id or not chunk_id:
            continue

        node_type = {
            "seed": "tree_seed",
            "neighbor": "tree_neighbor",
            "ancestor": "tree_ancestor",
        }.get(source, "tree_hit")

        preview = str(hit.get("text") or "").replace("\n", " ")
        preview = preview[:80] + ("…" if len(preview) > 80 else "")
        label = f"{source}:{idx + 1}"

        hit_node_id = f"tree::hit::{chunk_id}"
        nodes.append(
            {
                "id": hit_node_id,
                "name": label,
                "type": node_type,
                "kind": "tree",
                "display_type": "hit",
                "evidence": preview or " ",
            }
        )
        edges.append(
            {
                "id": f"tree::edge::{sec_id}::{chunk_id}::hit",
                "source_id": f"tree::section::{sec_id}",
                "target_id": hit_node_id,
                "edge_type": "hit",
                "label": source,
                "description": preview,
                "evidence": "",
                "kind": "tree",
            }
        )

    return nodes, edges


def _tree_browse_graph(
    rag: StandardRAG,
    standard_id: str,
    *,
    include_chunks: bool,
    max_chunks: int,
    focus_section_id: str | None,
    max_depth: int,
    compact_labels: bool,
) -> tuple[list[dict], list[dict]]:
    standards = rag.list_standards()
    standard = next((s for s in standards if s.get("id") == standard_id), None) or {"id": standard_id, "title": standard_id}

    sections = rag.list_sections(standard_id)
    sections_by_id = {str(sec.get("id") or ""): sec for sec in sections if sec.get("id")}

    children_by_parent: dict[str | None, list[dict[str, Any]]] = {}
    for sec in sections_by_id.values():
        pid = sec.get("parent_id")
        parent_key = str(pid) if pid else None
        children_by_parent.setdefault(parent_key, []).append(sec)

    for kids in children_by_parent.values():
        kids.sort(key=lambda s: int(s.get("order_index") or 0))

    included: set[str] = set()

    def include_ancestors(sec_id: str) -> None:
        current = sec_id
        hops = 0
        while current and current in sections_by_id and hops < 64:
            included.add(current)
            parent_id = sections_by_id[current].get("parent_id")
            current = str(parent_id) if parent_id else ""
            hops += 1

    def include_descendants(root_id: str) -> None:
        queue: list[tuple[str, int]] = [(root_id, 0)]
        while queue:
            current, depth = queue.pop(0)
            if current not in sections_by_id:
                continue
            included.add(current)
            if depth >= max_depth:
                continue
            for child in children_by_parent.get(current) or []:
                cid = str(child.get("id") or "")
                if cid and cid not in included:
                    queue.append((cid, depth + 1))

    if focus_section_id and focus_section_id in sections_by_id:
        include_ancestors(focus_section_id)
        include_descendants(focus_section_id)
    else:
        included = set(sections_by_id)

    nodes: list[dict[str, Any]] = [
        {
            "id": f"tree::standard::{standard_id}",
            "name": str(standard.get("title") or standard_id),
            "type": "tree_standard",
            "kind": "tree",
            "display_type": "standard",
            "evidence": " ",
        }
    ]
    edges: list[dict[str, Any]] = []

    for sec_id in included:
        sec = sections_by_id.get(sec_id) or {}
        number = str(sec.get("number") or "").strip()
        title = str(sec.get("title") or "").strip()
        if compact_labels and number:
            label = number
        else:
            label = " ".join(part for part in [number, _shorten(title, 30)] if part).strip() or sec_id
        nodes.append(
            {
                "id": f"tree::section::{sec_id}",
                "name": label,
                "type": "tree_section",
                "kind": "tree",
                "display_type": "section",
                "evidence": " ",
            }
        )

    for sec_id in included:
        sec = sections_by_id.get(sec_id) or {}
        parent_id = str(sec.get("parent_id") or "")
        parent_included = parent_id and parent_id in included
        source_id = f"tree::section::{parent_id}" if parent_included else f"tree::standard::{standard_id}"
        edges.append(
            {
                "id": f"tree::edge::{source_id}::{sec_id}::contains",
                "source_id": source_id,
                "target_id": f"tree::section::{sec_id}",
                "edge_type": "contains",
                "label": "contains",
                "description": "section",
                "evidence": "",
                "kind": "tree",
            }
        )

    if include_chunks and max_chunks > 0:
        allowed_section_ids = included
        chunks = [c for c in rag.store.list_chunks(standard_id=standard_id) if str(c.get("section_id") or "") in allowed_section_ids]
        chunks = chunks[:max_chunks]
        for chunk in chunks:
            chunk_id = str(chunk.get("id") or "")
            sec_id = str(chunk.get("section_id") or "")
            if not chunk_id or not sec_id:
                continue
            preview = _shorten(str(chunk.get("text") or ""), 90)
            nodes.append(
                {
                    "id": f"tree::chunk::{chunk_id}",
                    "name": f"chunk:{int(chunk.get('order_index') or 0)}",
                    "type": "tree_chunk",
                    "kind": "tree",
                    "display_type": "chunk",
                    "evidence": preview or " ",
                }
            )
            edges.append(
                {
                    "id": f"tree::edge::{sec_id}::{chunk_id}::chunk",
                    "source_id": f"tree::section::{sec_id}",
                    "target_id": f"tree::chunk::{chunk_id}",
                    "edge_type": "chunk",
                    "label": "chunk",
                    "description": preview,
                    "evidence": "",
                    "kind": "tree",
                }
            )

    return nodes, edges



def _node_editor(rag: StandardRAG, standard_id: str, nodes: list[dict]) -> None:
    st.dataframe(nodes, use_container_width=True, hide_index=True)
    sections = rag.list_sections(standard_id)
    section_options = {f"{section['number']} {section['title']}": section["id"] for section in sections}
    with st.form("create_node"):
        section_id = st.selectbox("Section", list(section_options), key="node_section")
        node_type = st.selectbox("Type", ["concept", "operation", "artifact"])
        name = st.text_input("Name")
        description = st.text_area("Description")
        keywords_text = st.text_input("Keywords", placeholder="comma-separated retrieval terms")
        extra_text = st.text_area("Extra JSON", value="{}", key="create_node_extra")
        evidence = st.text_area("Evidence")
        if st.form_submit_button("Create node"):
            rag.create_node(
                {
                    "standard_id": standard_id,
                    "section_id": section_options[section_id],
                    "type": node_type,
                    "name": name,
                    "description": description,
                    "keywords": _comma_list(keywords_text),
                    "extra": _parse_extra_json(extra_text),
                    "evidence": evidence,
                }
            )
            st.cache_resource.clear()
    with st.form("update_node"):
        node_ids = [node["id"] for node in nodes]
        selected = st.selectbox("Node", node_ids) if node_ids else ""
        current = next((node for node in nodes if node["id"] == selected), None)
        type_options = ["concept", "operation", "artifact"]
        current_type_index = type_options.index(current["type"]) if current and current["type"] in type_options else 0
        new_type = st.selectbox("Type", type_options, index=current_type_index, key="update_node_type")
        new_name = st.text_input("Name", value=current["name"] if current else "")
        new_description = st.text_area("Description", value=current["description"] if current else "")
        new_keywords = st.text_input("Keywords", value=", ".join(current["keywords"]) if current else "", key="update_node_keywords")
        new_extra = st.text_area("Extra JSON", value=_json_pretty(current["extra"]) if current else "{}", key="update_node_extra")
        new_evidence = st.text_area("Evidence", value=current["evidence"] if current else "", key="update_node_evidence")
        if st.form_submit_button("Update node") and selected:
            rag.update_node(
                selected,
                {
                    "type": new_type,
                    "name": new_name,
                    "description": new_description,
                    "keywords": _comma_list(new_keywords),
                    "extra": _parse_extra_json(new_extra),
                    "evidence": new_evidence,
                },
            )
            st.cache_resource.clear()
    with st.form("delete_node"):
        node_ids = [node["id"] for node in nodes]
        selected = st.selectbox("Delete node", node_ids, key="delete_node_id") if node_ids else ""
        if st.form_submit_button("Delete node") and selected:
            rag.delete_node(selected)
            st.cache_resource.clear()


def _edge_editor(rag: StandardRAG, standard_id: str, nodes: list[dict], edges: list[dict]) -> None:
    st.dataframe(edges, use_container_width=True, hide_index=True)
    node_options = {node["name"]: node["id"] for node in nodes}
    sections = rag.list_sections(standard_id)
    section_options = {f"{section['number']} {section['title']}": section["id"] for section in sections}
    with st.form("create_edge"):
        section_label = st.selectbox("Section", list(section_options), key="edge_section")
        source_label = st.selectbox("Source", list(node_options), key="edge_source") if node_options else ""
        target_label = st.selectbox("Target", list(node_options), key="edge_target") if node_options else ""
        edge_type = st.selectbox("Type", ["defines", "relates_to", "same_as", "uses", "produces", "transforms_to", "precedes", "applies_when", "requires", "defaults_to", "references"])
        label = st.text_input("Label")
        extra_text = st.text_area("Extra JSON", value="{}", key="create_edge_extra")
        evidence = st.text_area("Evidence", key="edge_evidence")
        if st.form_submit_button("Create edge") and source_label and target_label:
            rag.create_edge(
                {
                    "standard_id": standard_id,
                    "section_id": section_options[section_label],
                    "source_id": node_options[source_label],
                    "target_id": node_options[target_label],
                    "edge_type": edge_type,
                    "label": label,
                    "extra": _parse_extra_json(extra_text),
                    "evidence": evidence,
                }
            )
            st.cache_resource.clear()
    with st.form("update_edge"):
        edge_ids = [edge["id"] for edge in edges]
        selected = st.selectbox("Edge", edge_ids) if edge_ids else ""
        current = next((edge for edge in edges if edge["id"] == selected), None)
        edge_types = ["defines", "relates_to", "same_as", "uses", "produces", "transforms_to", "precedes", "applies_when", "requires", "defaults_to", "references"]
        current_type_index = edge_types.index(current["edge_type"]) if current and current["edge_type"] in edge_types else 0
        new_type = st.selectbox("Type", edge_types, index=current_type_index, key="update_edge_type")
        new_label = st.text_input("Label", value=current["label"] if current else "", key="update_edge_label")
        new_description = st.text_area("Description", value=current["description"] if current else "", key="update_edge_description")
        new_extra = st.text_area("Extra JSON", value=_json_pretty(current["extra"]) if current else "{}", key="update_edge_extra")
        new_evidence = st.text_area("Evidence", value=current["evidence"] if current else "", key="update_edge_evidence")
        if st.form_submit_button("Update edge") and selected:
            rag.update_edge(
                selected,
                {
                    "edge_type": new_type,
                    "label": new_label,
                    "description": new_description,
                    "extra": _parse_extra_json(new_extra),
                    "evidence": new_evidence,
                },
            )
            st.cache_resource.clear()
    with st.form("delete_edge"):
        edge_ids = [edge["id"] for edge in edges]
        selected = st.selectbox("Delete edge", edge_ids, key="delete_edge_id") if edge_ids else ""
        if st.form_submit_button("Delete edge") and selected:
            rag.delete_edge(selected)
            st.cache_resource.clear()


def _query_view(rag: StandardRAG) -> None:
    question = st.text_input("Question", "B 类标准不确定度如何评定？")
    top_k = st.slider("Top K", min_value=1, max_value=20, value=8)
    scope = cast(EvidenceScope, st.radio("Scope", ["local", "full"], horizontal=True))
    hops = st.number_input("Hops", min_value=0, max_value=20, value=3, step=1)
    debug = st.checkbox("Show debug data")
    if st.button("Run query"):
        result = rag.query(question, top_k=top_k, debug=debug, scope=scope, hops=int(hops)).to_dict(debug=debug)
        st.markdown(result["rendered"])
        st.json(result["sources"])
        if debug:
            st.json(result["debug"])


def _comma_list(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def _parse_extra_json(text: str) -> dict[str, Any]:
    loaded = json.loads(text or "{}")
    if not isinstance(loaded, dict):
        raise ValueError("extra JSON must be an object")
    return loaded


def _json_pretty(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)


def _extraction_view(rag: StandardRAG, standard_id: str | None) -> None:
    if standard_id is None:
        st.info("Index a standard first.")
        return
    sections = rag.list_sections(standard_id)
    labels = {f"{section['number']} {section['title']}": section["id"] for section in sections}
    selected = st.selectbox("Section", list(labels)) if labels else None
    if selected:
        section_id = labels[selected]
        st.write("Nodes")
        st.dataframe(rag.store.list_nodes(standard_id=standard_id, section_id=section_id), use_container_width=True, hide_index=True)
        st.write("Edges")
        st.dataframe(rag.store.list_edges(standard_id=standard_id, section_id=section_id), use_container_width=True, hide_index=True)
        st.write("Chunks")
        for chunk in rag.store.list_chunks(section_id=section_id):
            with st.expander(chunk["id"]):
                st.text(chunk["text"])
                jobs = [rag.store.get_job(chunk["id"], phase) for phase in ("nodes", "edges", "same_as", "embedding")]
                st.json([job for job in jobs if job])


if __name__ == "__main__":
    main()
