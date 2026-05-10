from __future__ import annotations

from standardrag.tree_parser import parse_markdown_tree_standard


def test_tree_parser_builds_three_level_numeric_outline_and_parents_items():
    markdown = """# 2. 不确定度

## 2.4 误差和不确定度

2.4.1 区分误差和不确定度很重要。

2.4.12 有此类误差的测量应予以剔除，不应将此类误差带进任何统计分析中。

2.5 第三版VIM中不确定度的定义

2.5.1 修订后的VIM引入了以下测量不确定度的定义：
"""

    standard = parse_markdown_tree_standard(markdown, source_path="CNAS-GL006.md")
    sections = {section.number: section for section in standard.sections}

    assert standard.title == "CNAS-GL006"
    assert "2" in sections
    assert "2.4" in sections
    assert "2.4.1" in sections
    assert "2.4.12" in sections
    assert sections["2.4.1"].parent_id == sections["2.4"].id
    assert sections["2.4.12"].parent_id == sections["2.4"].id


def test_tree_parser_ignores_standard_noise_lines_in_section_text():
    markdown = """# 2. 不确定度

## 2.4 误差和不确定度

第8页共138页

2019年3月15日发布 2019年3月15日实施

2.4.1 区分误差和不确定度很重要。
"""

    standard = parse_markdown_tree_standard(markdown, source_path="CNAS-GL006.md")
    body = "\n".join(section.text for section in standard.sections)

    assert "第8页共138页" not in body
    assert "2019年3月15日发布" not in body


def test_tree_parser_does_not_promote_four_level_subclauses_as_sections():
    markdown = """# 4.3.2 标准不确定度的 A 类评定

**4.3.2.1** A 类评定的方法。

正文。

**4.3.2.2** 贝塞尔公式法。
"""

    standard = parse_markdown_tree_standard(markdown, source_path="jjf.md")
    numbers = {section.number for section in standard.sections}

    assert "4.3.2" in numbers
    assert "4.3.2.1" not in numbers
    assert "4.3.2.2" not in numbers

    section = next(section for section in standard.sections if section.number == "4.3.2")
    assert "4.3.2.1" in section.text
    assert "4.3.2.2" in section.text
