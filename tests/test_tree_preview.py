from __future__ import annotations

from standardrag.tree_preview import build_tree_preview


def test_tree_preview_renders_outline_paths_and_sections():
    markdown = """# 2. 不确定度

## 2.4 误差和不确定度

2.4.1 区分误差和不确定度很重要。

2.5 第三版VIM中不确定度的定义
"""

    preview = build_tree_preview(markdown, source_path="CNAS-GL006.md", include_section_text=True)

    assert preview.standard_id == "standard::CNAS-GL006"
    assert "## Section outline" in preview.content
    assert "number=`2.4.1`" in preview.content
    assert "path=`2 不确定度 > 2.4 误差和不确定度 > 2.4.1 区分误差和不确定度很重要。`" in preview.content
    assert "## Sections" in preview.content
    assert "```text" in preview.content
    assert "2.4.1 区分误差和不确定度很重要。" in preview.content
