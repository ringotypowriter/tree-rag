from __future__ import annotations

from pathlib import Path

from standardrag.chunking import create_section_chunks
from standardrag.parser import parse_markdown_standard


def test_markdown_section_parsing_uses_truncated_fixture_sections(fixture_markdown: str):
    standard = parse_markdown_standard(fixture_markdown, source_path="jjf.md")

    assert standard.title == "jjf"
    assert [section.number for section in standard.sections] == ["1", "3.1", "3.21", "4.3.2", "4.3.3", "4.4"]
    assert all(section.id.startswith("section::jjf") for section in standard.sections)


def test_full_flow_fixture_covers_global_uncertainty_procedure_sections():
    markdown = Path("tests/fixtures/jjf_1059_1_2012_full_flow.md").read_text(encoding="utf-8")
    standard = parse_markdown_standard(markdown, source_path="jjf-full-flow.md")

    assert [section.number for section in standard.sections] == [
        "3.1",
        "4.1",
        "4.2",
        "4.3.1",
        "4.3.2",
        "4.3.3",
        "4.4",
        "4.5",
        "5.1",
        "5.2",
        "5.3",
    ]
    body = "\n".join(section.text for section in standard.sections)
    for expected in [
        "测量不确定度来源分析",
        "测量模型的建立",
        "标准不确定度的 A 类评定",
        "标准不确定度的 B 类评定",
        "合成标准不确定度的计算",
        "扩展不确定度的确定",
        "测量不确定度报告",
    ]:
        assert expected in body


def test_parser_uses_standard_plain_headings_when_mixed_markdown_misses_cnas_sections():
    markdown = """# CNAS

CNAS-GL006

## 化学分析中不确定度的评估指南

引言

本指南说明评估程序。

# 1. 应用范围和领域

1. 本指南给出了定量化学分析中评估和表述不确定度的详细指南。

1.2 本指南中未包括抽样操作有关的不确定度。

2. 不确定度

2.1 不确定度的定义。

3. 分析测量和不确定度

3.1 方法确认。

4. 测量不确定度的评估程序

4.1 不确定度评估应包含规定被测量、识别来源、量化分量和计算合成不确定度。

这些步骤构成后续不确定度评估的全局流程。

5. 第一步 被测量的表述

5.1 被测量的表述应清楚说明所测量的量。

## 8.1 标准不确定度

8.1.1 标准不确定度用标准偏差表示。
"""

    standard = parse_markdown_standard(markdown, source_path="CNAS-GL006.md")
    chunks = create_section_chunks(standard.sections, markdown, chunk_token_size=500)

    assert standard.title == "CNAS-GL006"
    section_numbers = [section.number for section in standard.sections]
    assert section_numbers[:2] == ["化学分析中不确定度的评估指南", "1"]
    for expected in ["2", "3", "4", "5", "8.1"]:
        assert expected in section_numbers
    assert {chunk.section_id for chunk in chunks} <= {section.id for section in standard.sections}
    assert any(chunk.section_id.startswith("section::CNAS-GL006::4") and "测量不确定度的评估程序" in chunk.text for chunk in chunks)


def test_parser_keeps_sentence_like_numbered_paragraphs_under_parent_section():
    markdown = """# CNAS

2 不确定度

2.4 误差和不确定度

2.4.1 区分误差和不确定度很重要。

2.4.12 有此类误差的测量应予以剔除，不应将此类误差带进任何统计分析中。

2.4.13 假误差并不总是很明显的。

2.5 第三版VIM中不确定度的定义

2.5.1 修订后的VIM引入了以下定义。
"""

    standard = parse_markdown_standard(markdown, source_path="CNAS-GL006.md")
    chunks = create_section_chunks(standard.sections, markdown, chunk_token_size=1000)
    section_numbers = [section.number for section in standard.sections]

    assert "2.4" in section_numbers
    assert "2.5" in section_numbers
    assert "2.4.12" not in section_numbers
    section_24 = next(section for section in standard.sections if section.number == "2.4")
    assert "2.4.12 有此类误差" in section_24.text
    assert any(chunk.section_id == section_24.id and "2.4.13 假误差" in chunk.text for chunk in chunks)


def test_parser_preserves_fenced_markdown_example_summary_hierarchy():
    markdown = """```markdown
# 示例 A4 利用实验室内部确认研究进行不确定度评估

面包中有机磷农药的测定

## 概要

目的

使用萃取和气相色谱方法测定面包中有机磷农药残留量。

测定程序

有机磷农药残留测定所需步骤见图 A4.1。
```

```markdown
# 示例 A5: 原子吸收光谱法测定陶瓷中镉溶出量

## 概要

本例说明镉溶出量测定。
```
"""

    standard = parse_markdown_standard(markdown, source_path="CNAS-GL006.md")
    sections = {section.number: section for section in standard.sections}
    a4 = sections["A4"]
    a5 = sections["A5"]

    assert a4.title == "利用实验室内部确认研究进行不确定度评估"
    assert a4.level == 1
    assert a5.title == "原子吸收光谱法测定陶瓷中镉溶出量"
    assert a5.level == 1
    # 修复1后，无编号的 ## 概要 不再作为独立 section，内容合并到示例中
    assert "概要" not in sections
    assert "目的" in a4.text
    assert "测定程序" in a4.text
    assert "本例说明镉溶出量测定" in a5.text


def test_parser_splits_example_subclauses_after_summary():
    markdown = """# 示例 A4 利用实验室内部确认研究进行不确定度评估

## 概要

目的

使用萃取和气相色谱方法测定面包中有机磷农药残留量。

A4.1 介绍

本例介绍内部确认数据。

A4.4 步骤 3：不确定度分量的量化

本节量化不确定度分量。
"""

    standard = parse_markdown_standard(markdown, source_path="CNAS-GL006.md")
    sections = {section.number: section for section in standard.sections}
    a4 = sections["A4"]
    subclause = sections["A4.4"]

    # 概要 合并到 A4 中，A4.4 仍是独立 section
    assert "目的" in a4.text
    assert "A4.1 介绍" not in a4.text
    assert subclause.parent_id == a4.id
    assert subclause.title == "步骤 3：不确定度分量的量化"


def test_parser_keeps_formula_and_no_space_definition_numbers_in_appendix_flow():
    markdown = """# 附录 B 定义

B.12 扩展不确定度

注 3：扩展不确定度 U 按下述公式由合成标准不确定度 uc 和包含因子 k 计算得到：

U = k × uc

B.13 包含因子

为获得扩展不确定度，对合成标准不确定度所乘的大于 1 的数。

B.14（不确定度的）A 类评定

对在规定测量条件下测得的量值用统计分析的方法进行的测量不确定度分量的评定。

B.15（不确定度的）B 类评定

用不同于测量不确定度 A 类评定的方法对测量不确定度分量进行的评定。
"""

    standard = parse_markdown_standard(markdown, source_path="CNAS-GL006.md")
    sections = {section.number: section for section in standard.sections}

    assert "U" not in sections
    assert "U = k × uc" in sections["B.12"].text
    assert sections["B.13"].parent_id == sections["附录B"].id
    assert sections["B.14"].title == "（不确定度的）A 类评定"
    assert sections["B.15"].title == "（不确定度的）B 类评定"


def test_parser_does_not_parent_new_appendix_letter_under_previous_appendix():
    markdown = """# 附录 D 分析不确定度来源

D.4 例子

D appendix text.

E.1 分布函数

E appendix text.

E.2 电子表格方法计算不确定度

Spreadsheet text.
"""

    standard = parse_markdown_standard(markdown, source_path="CNAS-GL006.md")
    sections = {section.number: section for section in standard.sections}

    assert sections["D.4"].parent_id == sections["附录D"].id
    assert sections["E.1"].parent_id is None
    assert sections["E.2"].parent_id is None


def test_parser_skips_markdown_caption_headings_and_accepts_plain_example_heading():
    markdown = """# 例 A6: 动物饲料中粗纤维的测试

## 表 A6.2: 方法的协同研究和内部重复性检查的结果汇总

| 样品 | 平均值 |
| --- | --- |
| A | 1 |

示例 A7 使用双同位素稀释和电感耦合等离子体质谱测定水中的铅含量

A7.1 介绍

本例说明 IDMS。
"""

    standard = parse_markdown_standard(markdown, source_path="CNAS-GL006.md")
    sections = {section.number: section for section in standard.sections}

    assert not any(section.title.startswith("表 A6.2") for section in standard.sections)
    assert sections["A7"].title == "使用双同位素稀释和电感耦合等离子体质谱测定水中的铅含量"
    assert sections["A7.1"].parent_id == sections["A7"].id


def test_parser_repairs_example_subclause_prefix_lost_by_ocr():
    markdown = """# 示例 A5 原子吸收光谱法测定陶瓷中镉溶出量

5.4 步骤 3：量化不确定度来源

量化正文。
"""

    standard = parse_markdown_standard(markdown, source_path="CNAS-GL006.md")
    sections = {section.number: section for section in standard.sections}

    assert "5.4" not in sections
    assert sections["A5.4"].parent_id == sections["A5"].id
    assert sections["A5.4"].title == "步骤 3：量化不确定度来源"


def test_section_aware_chunks_come_from_standard_chunker(fixture_markdown: str):
    standard = parse_markdown_standard(fixture_markdown, source_path="jjf.md")
    chunks = create_section_chunks(standard.sections, fixture_markdown, chunk_token_size=300)
    section_ids = {section.id for section in standard.sections}

    assert len(chunks) > len(standard.sections)
    assert all(chunk.section_id in section_ids for chunk in chunks)
    assert all("[section]" in chunk.text and "[path]" in chunk.text for chunk in chunks)
    assert any("4.3.3" in chunk.section_id and "B 类标准不确定度" in chunk.text for chunk in chunks)
    assert not any(chunk.section_id.endswith("::4.4") and "B 类标准不确定度的 B 类评定流程图" in chunk.text for chunk in chunks)
