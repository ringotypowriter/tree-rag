from __future__ import annotations

from standardrag.section_summary import build_section_summary_text, extract_keywords


def test_extract_keywords_mixed_zh_en():
    text = "测量不确定度 相关系数 协方差 计算 calibration curve pipette repeated use"
    kws = extract_keywords(text, top_n=12)
    # Expect some Chinese technical terms to survive
    assert any(k in kws for k in ["不确定度", "相关系数", "协方差"])
    # Expect English tokens to survive
    assert any(k in kws for k in ["calibration", "pipette"]) 


def test_build_section_summary_text_structure():
    out = build_section_summary_text(
        number="4.2",
        title="测量模型的建立",
        child_lines=["4.2.1 测量模型", "4.2.2 输入量"],
        keywords=["测量", "模型", "calibration"],
        max_children=10,
        max_keywords=10,
    )
    assert out.startswith("4.2 测量模型的建立")
    assert "Children:" in out
    assert "Keywords:" in out
