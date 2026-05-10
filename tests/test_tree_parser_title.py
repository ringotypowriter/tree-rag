from __future__ import annotations

from standardrag.tree_parser import parse_markdown_tree_standard


def test_tree_parser_strips_fixed_suffix_from_standard_id_title():
    standard = parse_markdown_tree_standard("# 1. A\n\n1.1 B\n", source_path="CNAS-GL006.fixed.md")
    assert standard.title == "CNAS-GL006"
    assert standard.id == "standard::CNAS-GL006"


def test_tree_parser_strips_with_examples_suffix_from_standard_id_title():
    standard = parse_markdown_tree_standard("# 1. A\n\n1.1 B\n", source_path="CNAS-GL006.fixed.with_examples.md")
    assert standard.title == "CNAS-GL006"
    assert standard.id == "standard::CNAS-GL006"
