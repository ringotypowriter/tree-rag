from __future__ import annotations

import math
import re
from collections import Counter

import jieba
import jieba.posseg as pseg


_CN_STOPWORDS = {
    "的",
    "了",
    "在",
    "对",
    "与",
    "和",
    "或",
    "及",
    "以及",
    "并",
    "将",
    "把",
    "为",
    "是",
    "由",
    "中",
    "上",
    "下",
    "等",
    "及其",
    "其",
    "本",
    "该",
    "此",
    "一个",
    "一种",
    "如何",
    "什么",
    "进行",
}

_EN_STOPWORDS = {
    # English function words
    "the",
    "a",
    "an",
    "and",
    "or",
    "of",
    "to",
    "in",
    "on",
    "for",
    "with",
    "by",
    "from",
    "as",
    "is",
    "are",
    "be",
    "been",
    "being",
    "this",
    "that",
    "these",
    "those",
    "how",
    "what",
    "when",
    "should",
    "can",
    "could",
    "would",
    "may",
    "might",
    "into",

    # LaTeX-ish tokens that frequently pollute math-heavy standards
    "left",
    "right",
    "frac",
    "sqrt",
    "sum",
    "partial",
    "cdots",
    "ldots",
    "times",
    "text",
    "mathrm",
    "overline",
    "leq",
    "geq",
    "approx",
    "pm",
}


def _tokenize_filtered(text: str) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []

    cn_tokens: list[str] = []
    en_tokens: list[str] = []

    # Chinese tokens
    for w in pseg.cut(text):
        token = w.word.strip()
        if not token:
            continue
        if token in _CN_STOPWORDS:
            continue
        if re.fullmatch(r"[\d.]+", token):
            continue
        if re.fullmatch(r"\W+", token):
            continue

        flag = (w.flag or "").lower()
        if flag.startswith(("n", "v")) and len(token) >= 2:
            cn_tokens.append(token)

    # English tokens
    for token in re.findall(r"[A-Za-z]{2,}", text):
        t = token.lower()
        if t in _EN_STOPWORDS:
            continue
        en_tokens.append(t)

    return cn_tokens + en_tokens


def extract_keywords(text: str, *, top_n: int = 24) -> list[str]:
    """Deterministic keyword extraction for section summaries.

    - Chinese: jieba POS tagger; keep nouns/verbs-ish tokens and drop stopwords.
    - English: regex tokens; drop stopwords.

    Returns high-frequency tokens (desc), tie-broken by token length (desc).
    """

    text = (text or "").strip()
    if not text:
        return []

    cn_counter: Counter[str] = Counter()
    en_counter: Counter[str] = Counter()

    for t in _tokenize_filtered(text):
        if re.fullmatch(r"[A-Za-z]{2,}", t):
            en_counter[t] += 1
        else:
            cn_counter[t] += 1

    def sort_key(item: tuple[str, int]) -> tuple[int, int, str]:
        tok, cnt = item
        return (-cnt, -len(tok), tok)

    cn = [tok for tok, _ in sorted(cn_counter.items(), key=sort_key)[:top_n]]
    en = [tok for tok, _ in sorted(en_counter.items(), key=sort_key)[: max(8, top_n // 3)]]

    # Stable merge: prefer Chinese then English
    out: list[str] = []
    for t in cn + en:
        if t not in out:
            out.append(t)
    return out[:top_n]


def compute_tfidf_keywords(docs_by_id: dict[str, str], *, top_n: int = 24) -> dict[str, list[str]]:
    """Compute TF-IDF keywords over a set of documents using our filtered tokens.

    IDF is computed from this docs set (not jieba's external corpus).
    """

    tokenized: dict[str, list[str]] = {doc_id: _tokenize_filtered(text) for doc_id, text in docs_by_id.items()}
    N = max(1, len(tokenized))

    # document frequency
    df: Counter[str] = Counter()
    for tokens in tokenized.values():
        for t in set(tokens):
            df[t] += 1

    out: dict[str, list[str]] = {}
    for doc_id, tokens in tokenized.items():
        tf = Counter(tokens)
        scored: list[tuple[str, float, int, int]] = []
        for t, cnt in tf.items():
            d = int(df.get(t) or 0)
            idf = math.log((N + 1) / (d + 1))
            scored.append((t, float(cnt * idf), int(cnt), d))
        scored.sort(key=lambda x: (-x[1], -x[2], x[0]))
        out[doc_id] = [t for t, *_ in scored[:top_n]]
    return out


def build_section_summary_text(
    *,
    number: str,
    title: str,
    child_lines: list[str],
    keywords: list[str],
    max_children: int = 30,
    max_keywords: int = 24,
) -> str:
    child_lines = [c.strip() for c in (child_lines or []) if c and c.strip()]
    child_lines = child_lines[:max_children]
    keywords = [k.strip() for k in (keywords or []) if k and k.strip()][:max_keywords]

    parts: list[str] = []
    parts.append(f"{number} {title}".strip())
    if child_lines:
        parts.append("Children:")
        parts.extend([f"- {line}" for line in child_lines])
    if keywords:
        parts.append("Keywords: " + ", ".join(keywords))
    return "\n".join(parts).strip() + "\n"
