from __future__ import annotations

from collections.abc import Sequence

import pytest

from standardrag.standard_chunking import Tokenizer, TokenizerInterface, chunking_by_standard_markdown


class DummyTokenizer(TokenizerInterface):
    def encode(self, content: str) -> list[int]:
        return [ord(ch) for ch in content]

    def decode(self, tokens: Sequence[int]) -> str:
        return "".join(chr(token) for token in tokens)


def make_tokenizer() -> Tokenizer:
    return Tokenizer(model_name="dummy", tokenizer=DummyTokenizer())


def contents(chunks):
    return [chunk["content"] for chunk in chunks]


def test_markdown_headings_preserve_parent_path_without_empty_parent_chunks():
    tokenizer = make_tokenizer()
    text = """
# 1 Scope

Scope text.

# 2 Uncertainty

## 2.1 Definition

Definition text.

## 2.2 Sources

Sources text.
"""

    chunk_texts = contents(chunking_by_standard_markdown(tokenizer, text, chunk_token_size=1000))

    assert not any("[title] 2 Uncertainty\n" in chunk for chunk in chunk_texts)
    assert any("[path] 2 Uncertainty > 2.1 Definition" in chunk for chunk in chunk_texts)
    assert any("[path] 2 Uncertainty > 2.2 Sources" in chunk for chunk in chunk_texts)


def test_plain_single_number_headings_must_form_main_outline_sequence():
    tokenizer = make_tokenizer()
    text = """
1 Scope

Scope text.

2 Normative references

References text.

3 Terms and definitions

Term text.

3 A repeated numbered paragraph inside the same section must remain body text.

More body text.
"""

    chunk_texts = contents(chunking_by_standard_markdown(tokenizer, text, chunk_token_size=1000))

    assert any("[title] 1 Scope" in chunk for chunk in chunk_texts)
    assert any("[title] 2 Normative references" in chunk for chunk in chunk_texts)
    assert any("[title] 3 Terms and definitions" in chunk for chunk in chunk_texts)
    assert not any("[title] 3 A repeated numbered paragraph" in chunk for chunk in chunk_texts)
    assert any("3 A repeated numbered paragraph inside the same section must remain body text." in chunk for chunk in chunk_texts)


def test_plain_numbered_items_after_appendix_are_not_promoted_to_top_level():
    tokenizer = make_tokenizer()
    text = """
1 Scope

Scope text.

2 Method

Method text.

Appendix A Example

Example introduction.

A.1 Model

Model text.

1 Temperature

This is an item inside the appendix example.

2 Length

This is another item inside the appendix example.
"""

    chunk_texts = contents(chunking_by_standard_markdown(tokenizer, text, chunk_token_size=1000))

    assert not any("[title] 1 Temperature" in chunk for chunk in chunk_texts)
    assert not any("[title] 2 Length" in chunk for chunk in chunk_texts)
    assert any("[path] Appendix A Example > A.1 Model" in chunk for chunk in chunk_texts)
    assert "1 Temperature" in next(chunk for chunk in chunk_texts if "[title] A.1 Model" in chunk)


def test_markdown_numbered_subheadings_inside_appendix_keep_appendix_parent():
    tokenizer = make_tokenizer()
    text = """
# Appendix C Sources

## 1 Sampling

Sampling text.

## 2 Sample preparation

Preparation text.
"""

    chunk_texts = contents(chunking_by_standard_markdown(tokenizer, text, chunk_token_size=1000))

    assert any("[path] Appendix C Sources > 1 Sampling" in chunk for chunk in chunk_texts)
    assert any("[path] Appendix C Sources > 2 Sample preparation" in chunk for chunk in chunk_texts)


def test_sentence_like_multilevel_numbered_paragraphs_remain_inside_parent_section():
    tokenizer = make_tokenizer()
    text = """
2 不确定度

2.4 误差和不确定度

2.4.1 区分误差和不确定度很重要。

2.4.12 有此类误差的测量应予以剔除，不应将此类误差带进任何统计分析中。

2.4.13 假误差并不总是很明显的。

2.5 第三版VIM中不确定度的定义

2.5.1 修订后的VIM引入了以下定义。
"""

    chunk_texts = contents(chunking_by_standard_markdown(tokenizer, text, chunk_token_size=1000))

    assert not any("[title] 2.4.12" in chunk for chunk in chunk_texts)
    assert not any("[title] 2.4.13" in chunk for chunk in chunk_texts)
    section_chunk = next(chunk for chunk in chunk_texts if "[title] 2.4 误差和不确定度" in chunk)
    assert "2.4.12 有此类误差" in section_chunk
    assert "2.4.13 假误差" in section_chunk
    assert any("[title] 2.5 第三版VIM中不确定度的定义" in chunk for chunk in chunk_texts)


def test_fenced_markdown_example_summary_stays_under_example():
    tokenizer = make_tokenizer()
    text = """```markdown
# 示例 A4 利用实验室内部确认研究进行不确定度评估

面包中有机磷农药的测定

## 概要

目的

使用萃取和气相色谱方法测定面包中有机磷农药残留量。
```
"""

    chunk_texts = contents(chunking_by_standard_markdown(tokenizer, text, chunk_token_size=1000))

    assert not any("[title] 概要" in chunk for chunk in chunk_texts)
    # 只有一个 section，走 fallback 路径，无 context header；概要内容合并到 示例A4 chunk 中
    example_chunk = next(chunk for chunk in chunk_texts if "示例 A4" in chunk)
    assert "概要" in example_chunk
    assert "目的" in example_chunk
    assert "A4.4 步骤" not in example_chunk
    assert "面包中有机磷农药的测定" in example_chunk



def test_example_subclauses_with_letter_digit_prefix_split_from_summary():
    tokenizer = make_tokenizer()
    text = """# 示例 A4 利用实验室内部确认研究进行不确定度评估

## 概要

目的

使用萃取和气相色谱方法测定面包中有机磷农药残留量。

A4.1 介绍

本例介绍内部确认数据。

A4.4 步骤 3：不确定度分量的量化

本节量化不确定度分量。
"""

    chunk_texts = contents(chunking_by_standard_markdown(tokenizer, text, chunk_token_size=1000))
    example_chunk = next(chunk for chunk in chunk_texts if "[section] 示例A4" in chunk)

    assert "A4.1 介绍" not in example_chunk
    assert any("[title] A4.1 介绍" in chunk for chunk in chunk_texts)
    assert any("[title] A4.4 步骤 3：不确定度分量的量化" in chunk for chunk in chunk_texts)


def test_formula_lines_and_no_space_definition_numbers_stay_in_appendix_clause_flow():
    tokenizer = make_tokenizer()
    text = """
# 附录 B 定义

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

    chunk_texts = contents(chunking_by_standard_markdown(tokenizer, text, chunk_token_size=1000))

    assert not any("[title] U = k × uc" in chunk for chunk in chunk_texts)
    assert "U = k × uc" in next(chunk for chunk in chunk_texts if "[title] B.12 扩展不确定度" in chunk)
    assert any("[path] 附录 B 定义 > B.13 包含因子" in chunk for chunk in chunk_texts)
    assert any("[title] B.14（不确定度的）A 类评定" in chunk for chunk in chunk_texts)
    assert any("[title] B.15（不确定度的）B 类评定" in chunk for chunk in chunk_texts)


def test_markdown_numbered_paragraph_headings_and_captions_are_not_sections():
    tokenizer = make_tokenizer()
    text = """
# 7 第三步 量化不确定度

## 7.12 单个不确定度分量的试验估计

# 7.12.2 随机效应：可通过重复性试验测量，标准不确定度以被测量值的标准偏差来表示。

随机效应正文。

## 表 A6.2: 方法的协同研究和内部重复性检查的结果汇总

| 样品 | 平均值 |
| --- | --- |
| A | 1 |

示例 A7 使用双同位素稀释和电感耦合等离子体质谱测定水中的铅含量

A7.1 介绍

本例说明 IDMS。
"""

    chunk_texts = contents(chunking_by_standard_markdown(tokenizer, text, chunk_token_size=1000))

    assert not any("[title] 7.12.2" in chunk for chunk in chunk_texts)
    assert "7.12.2 随机效应" in next(chunk for chunk in chunk_texts if "[title] 7.12 单个不确定度分量的试验估计" in chunk)
    assert not any("[title] 表 A6.2" in chunk for chunk in chunk_texts)
    assert any("[path] 示例 A7 使用双同位素稀释和电感耦合等离子体质谱测定水中的铅含量 > A7.1 介绍" in chunk for chunk in chunk_texts)


def test_lettered_appendix_clauses_do_not_remain_under_previous_appendix():
    tokenizer = make_tokenizer()
    text = """
# 附录 D 分析不确定度来源

D.4 例子

D appendix text.

E.1 分布函数

E appendix text.

E.2 电子表格方法计算不确定度

Spreadsheet text.
"""

    chunk_texts = contents(chunking_by_standard_markdown(tokenizer, text, chunk_token_size=1000))

    assert any("[path] 附录 D 分析不确定度来源 > D.4 例子" in chunk for chunk in chunk_texts)
    assert any("[path] E.1 分布函数" in chunk for chunk in chunk_texts)
    assert not any("[path] 附录 D 分析不确定度来源 > E.1 分布函数" in chunk for chunk in chunk_texts)


def test_long_sections_split_without_path_corruption_or_token_overrun():
    tokenizer = make_tokenizer()
    long_body = "\n\n".join(f"Paragraph {i} " + "x" * 80 for i in range(8))
    text = f"""
# 1 Scope

Short text.

# 2 Method

## 2.1 Long clause

{long_body}
"""

    chunks = chunking_by_standard_markdown(tokenizer, text, chunk_token_size=260, chunk_overlap_token_size=20)
    chunk_texts = contents(chunks)
    long_chunks = [chunk for chunk in chunk_texts if "2.1 Long clause" in chunk]

    assert len(long_chunks) > 1
    assert all("[path] 2 Method > 2.1 Long clause / part" in chunk for chunk in long_chunks)
    assert all(chunk["tokens"] <= 260 for chunk in chunks)
