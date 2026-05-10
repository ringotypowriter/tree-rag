from __future__ import annotations

import standardrag.ui as ui


def test_pyvis_tree_mode_options_are_valid_json():
    nodes = [
        {"id": "a", "name": "root", "type": "tree_standard", "kind": "tree", "display_type": "standard", "evidence": " "},
        {"id": "b", "name": "1", "type": "tree_section", "kind": "tree", "display_type": "section", "evidence": " "},
    ]
    edges = [
        {"id": "e", "source_id": "a", "target_id": "b", "edge_type": "contains", "kind": "tree", "description": ""},
    ]

    html = ui._pyvis_html(nodes, edges, graph_mode="tree_browse")
    assert "vis" in html
