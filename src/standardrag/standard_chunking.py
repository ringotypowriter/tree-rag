from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

logger = logging.getLogger(__name__)


class ChunkTokenLimitExceededError(ValueError):
    def __init__(self, chunk_tokens: int, chunk_token_limit: int, chunk_preview: str):
        super().__init__(
            f"chunk token limit exceeded: tokens={chunk_tokens} limit={chunk_token_limit} preview={chunk_preview!r}"
        )
        self.chunk_tokens = chunk_tokens
        self.chunk_token_limit = chunk_token_limit
        self.chunk_preview = chunk_preview


class TokenizerInterface(Protocol):
    def encode(self, content: str) -> list[int]:
        ...

    def decode(self, tokens: Sequence[int]) -> str:
        ...


@dataclass(frozen=True)
class Tokenizer:
    model_name: str
    tokenizer: TokenizerInterface

    def encode(self, content: str) -> list[int]:
        return self.tokenizer.encode(content)

    def decode(self, tokens: Sequence[int]) -> str:
        return self.tokenizer.decode(tokens)


class _TiktokenEncoding:
    def __init__(self, encoding: Any):
        self.encoding = encoding

    def encode(self, content: str) -> list[int]:
        return list(self.encoding.encode(content))

    def decode(self, tokens: Sequence[int]) -> str:
        return self.encoding.decode(list(tokens))


class TiktokenTokenizer(Tokenizer):
    def __init__(self, model_name: str = "gpt-4o-mini"):
        import tiktoken

        super().__init__(
            model_name=model_name,
            tokenizer=_TiktokenEncoding(tiktoken.encoding_for_model(model_name)),
        )


_FRONT_MATTER_PATTERNS = [
    re.compile(r"^\s*#+\s*[A-Z][A-Z0-9/ ._-]*(?:[:：]?\d{4})?\s*$"),
    re.compile(r"^\s*#+\s*版权声明\s*$"),
    re.compile(r"^\s*#+\s*前\s*言\s*$"),
    re.compile(r"^\s*\|.*目录.*\|\s*$"),
    re.compile(r"^\s*目录\s*$"),
]

_NOISE_LINE_PATTERNS = [
    re.compile(r"^\s*```(?:markdown)?\s*$"),
    re.compile(r"^\s*```\s*$"),
    re.compile(r"^\s*---\s*$"),
    re.compile(r"^\s*(?:#+\s*)?[A-Z][A-Z0-9/ ._-]*(?:[:：]?\d{4})?\s*$"),
    re.compile(r"^\s*第\s*\d+\s*页\s*共\s*\d+\s*页\s*$"),
    re.compile(r"^\s*(?:\d{4}年\d{1,2}月\d{1,2}日\s*)?(?:发布|实施)(?:\s+(?:\d{4}年\d{1,2}月\d{1,2}日\s*)?(?:发布|实施))?\s*$"),
]

_HEADING_RE = re.compile(r"^(?P<hashes>#{1,6})\s*(?P<title>\S.+?)\s*$")
_SECTION_PREFIX_PATTERN = (
    r"(?:\d+(?:\.\d+)*\.?|[A-Z]\d+(?:\.\d+)*\.?|[A-Z](?:\.\d+)+\.?|"
    r"附录\s*[A-Z]|(?:Appendix|Annex)\s+[A-Z]|(?:例子|示例|例)\s*[A-Z]?\d+)"
)

_PLAIN_HEADING_RE = re.compile(rf"^(?P<title>{_SECTION_PREFIX_PATTERN}(?:\s+|(?=[（(]))[^.．·]{{2,80}})\s*$")

_TOC_LINE_RE = re.compile(
    r"^\s*(?:\|.*\||(?:\d+(?:\.\d+)*\.?|[A-H]\d+(?:\.\d+)*\.?|[A-H](?:\.\d+)*\.?|附录\s*[A-H]|(?:例子|示例)\s*A?\d+)"
    r".*[.．·]{2,}\s*\d+\s*)$"
)


def chunking_by_token_size(
    tokenizer: Tokenizer,
    content: str,
    split_by_character: str | None = None,
    split_by_character_only: bool = False,
    chunk_overlap_token_size: int = 100,
    chunk_token_size: int = 1200,
) -> list[dict[str, Any]]:
    if split_by_character:
        parts = [part for part in content.split(split_by_character) if part.strip()]
        if not split_by_character_only:
            parts = [split_by_character.join(parts)]
    else:
        parts = [content]

    results: list[dict[str, Any]] = []
    for part in parts:
        tokens = tokenizer.encode(part)
        if len(tokens) <= chunk_token_size:
            text = tokenizer.decode(tokens)
            results.append({"tokens": len(tokens), "content": text, "chunk_order_index": len(results)})
            continue
        start = 0
        while start < len(tokens):
            end = min(len(tokens), start + chunk_token_size)
            text = tokenizer.decode(tokens[start:end])
            results.append({"tokens": len(tokenizer.encode(text)), "content": text, "chunk_order_index": len(results)})
            if end == len(tokens):
                break
            start = max(0, end - chunk_overlap_token_size)
    return results


def _is_noise_line(line: str) -> bool:
    return any(pattern.match(line) for pattern in _NOISE_LINE_PATTERNS)


def _is_toc_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    return bool(_TOC_LINE_RE.match(stripped))


def _looks_like_front_matter_heading(line: str) -> bool:
    return any(pattern.match(line) for pattern in _FRONT_MATTER_PATTERNS)


def _clean_standard_markdown(content: str) -> str:
    lines = content.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    cleaned: list[str] = []
    in_toc = False
    in_front_matter = False

    for line in lines:
        stripped = line.strip()
        if _is_noise_line(line):
            continue
        if _looks_like_front_matter_heading(line):
            in_toc = "目录" in stripped
            in_front_matter = not in_toc
            continue
        if in_toc:
            if re.match(r"^\s*#+\s*(?:引\s*言|1\s*[.．、]?\s*)", line) or re.match(
                r"^\s*1\s*[.．、]?\s+",
                stripped,
            ):
                in_toc = False
            else:
                continue
        if in_front_matter:
            if stripped.startswith("#") and not _looks_like_front_matter_heading(line):
                in_front_matter = False
            elif re.match(r"^\d+(?:\.\d+)*\s+", stripped) or re.match(r"^[A-Z]\d+(?:\.\d+)*\s+", stripped):
                in_front_matter = False
            else:
                continue
        if _is_toc_line(line):
            continue
        cleaned.append(line.rstrip())

    text = "\n".join(cleaned)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def _markdown_heading(line: str) -> tuple[str, int] | None:
    match = _HEADING_RE.match(line.strip())
    if not match:
        return None
    title = match.group("title").strip()
    if _is_caption_heading(title) or _looks_like_numbered_paragraph(title) or _looks_like_document_title_heading(title):
        return None
    return title, _effective_heading_level(title, len(match.group("hashes")))


def _plain_heading_title(line: str) -> str | None:
    match = _PLAIN_HEADING_RE.match(line.strip())
    if not match:
        return None
    title = match.group("title").strip()
    if _looks_like_numbered_paragraph(title):
        return None
    return title


def _looks_like_numbered_paragraph(title: str) -> bool:
    return bool(re.search(r"[。！？；;：:]\s*$", title))


def _is_caption_heading(title: str) -> bool:
    return bool(re.match(r"^(?:表|图)\s*[A-Z]?\d+(?:\.\d+)*\s*[:：]?\s+", title.strip()))


def _looks_like_document_title_heading(title: str) -> bool:
    return bool(re.match(r"^[A-Z]{2,}[A-Z0-9/ ._-]*\d[A-Z0-9/ .:_-]*\s+\S+", title.strip()))


def _effective_heading_level(title: str, markdown_level: int) -> int:
    prefix = _section_prefix(title).rstrip(".")
    if _is_structured_prefix(prefix):
        return _section_level(title)
    return markdown_level


def _section_prefix(title: str) -> str:
    match = re.match(rf"^({_SECTION_PREFIX_PATTERN})", title)
    return match.group(1).replace(" ", "") if match else title[:24]


def _section_level(title: str) -> int:
    prefix = _section_prefix(title).rstrip(".")
    if prefix.startswith(("附录", "Appendix", "Annex")):
        return 1
    if prefix.startswith(("例子", "示例", "例")):
        return 1
    if re.match(r"^[A-Z]\d+(?:\.\d+)+", prefix):
        return prefix.count(".") + 1
    if re.match(r"^[A-Z](?:\.\d+)+", prefix):
        return prefix.count(".") + 1
    if re.match(r"^\d+(?:\.\d+)*", prefix):
        return prefix.count(".") + 1
    return 1


def _is_appendix_prefix(prefix: str) -> bool:
    return bool(re.match(r"^(附录[A-Z]|(?:Appendix|Annex)[A-Z]|[A-Z]\d+(?:\.\d+)*|[A-Z](?:\.\d+)+)$", prefix.rstrip(".")))


def _is_example_prefix(prefix: str) -> bool:
    return bool(re.match(r"^(?:例子|示例|例)[A-Z]?\d+$", prefix.rstrip(".")))


def _is_structured_prefix(prefix: str) -> bool:
    return bool(
        re.match(
            r"^(?:\d+(?:\.\d+)*|[A-Z]\d+(?:\.\d+)*|[A-Z](?:\.\d+)+|附录[A-Z]|(?:Appendix|Annex)[A-Z]|(?:例子|示例|例)[A-Z]?\d+)$",
            prefix.rstrip("."),
        )
    )


def _is_single_numeric_prefix(prefix: str) -> bool:
    return bool(re.match(r"^\d+\.?$", prefix))


def _is_multilevel_prefix(prefix: str) -> bool:
    normalized = prefix.rstrip(".")
    return "." in normalized and bool(re.match(r"^(?:\d+(?:\.\d+)+|[A-Z]\d+(?:\.\d+)+|[A-Z](?:\.\d+)+)$", normalized))


def _top_numeric_prefix(title: str) -> int:
    match = re.match(r"^(\d+)(?:\.|$)", _section_prefix(title).rstrip("."))
    return int(match.group(1)) if match else 0


def _should_accept_plain_heading(
    title: str,
    last_plain_top_number: int,
    appendix_seen: bool,
    current_level: int,
    current_title: str,
) -> tuple[bool, int, bool]:
    prefix = _section_prefix(title)
    if _is_appendix_prefix(prefix):
        return True, last_plain_top_number, True
    if _is_example_prefix(prefix):
        return True, last_plain_top_number, appendix_seen
    if _is_multilevel_prefix(prefix):
        return True, last_plain_top_number, appendix_seen
    if _is_single_numeric_prefix(prefix):
        number = int(prefix.rstrip("."))
        current_top_number = _top_numeric_prefix(current_title)
        if current_level <= 2 and not appendix_seen and number == last_plain_top_number + 1 and number == current_top_number + 1:
            return True, number, appendix_seen
        return False, last_plain_top_number, appendix_seen
    return False, last_plain_top_number, appendix_seen


def _split_sections(content: str) -> list[tuple[str, str, int]]:
    sections: list[tuple[str, list[str], int]] = []
    current_title = "Document"
    current_lines: list[str] = []
    current_level = 1
    seen_structured_heading = False
    last_plain_top_number = 0
    appendix_seen = False
    path_stack: list[str] = []

    for line in content.split("\n"):
        heading = _markdown_heading(line)
        title = None
        level = None
        if heading is not None:
            title, level = heading
            prefix = _section_prefix(title)
            if seen_structured_heading and not _is_structured_prefix(prefix):
                heading = None
                title = None
                level = None
            else:
                seen_structured_heading = True
                if _is_appendix_prefix(prefix):
                    appendix_seen = True
                if _is_single_numeric_prefix(prefix):
                    last_plain_top_number = max(last_plain_top_number, int(prefix.rstrip(".")))
        if heading is None:
            plain_title = _plain_heading_title(line)
            if plain_title is not None:
                accepted, last_plain_top_number, appendix_seen = _should_accept_plain_heading(
                    plain_title,
                    last_plain_top_number,
                    appendix_seen,
                    current_level,
                    current_title,
                )
                if accepted:
                    title = plain_title
                    level = _section_level(plain_title)
                    seen_structured_heading = True

        if title is not None and level is not None:
            title = _normalize_contextual_heading_title(title, path_stack)
            level = _contextual_heading_level(title, path_stack, level)
            if _should_reset_section_stack(title, path_stack, level):
                path_stack = []
            path_stack = _trim_section_stack_for_heading(title, path_stack)
            if current_lines and current_title != "Document":
                sections.append((current_title, current_lines, current_level))
            current_title = title
            current_level = level
            current_lines = [line]
            path_stack = path_stack[: max(0, level - 1)]
            path_stack.append(title)
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_title, current_lines, current_level))

    if not seen_structured_heading:
        return []
    return [
        (title, "\n".join(lines).strip(), level)
        for title, lines, level in sections
        if "\n".join(lines).strip()
    ]


def _clause_letter(title: str) -> str | None:
    prefix = _section_prefix(title).rstrip(".")
    match = re.match(r"^([A-Z])(?:\.\d+)+$", prefix)
    return match.group(1) if match else None


def _appendix_root_letter(title: str) -> str | None:
    prefix = _section_prefix(title).rstrip(".")
    match = re.match(r"^(?:附录|Appendix|Annex)([A-Z])$", prefix)
    if match:
        return match.group(1)
    return _clause_letter(title)


def _should_reset_section_stack(title: str, path_stack: list[str], level: int | None = None) -> bool:
    current_letter = _clause_letter(title)
    if current_letter is None or not path_stack:
        return False
    root_title = path_stack[0]
    root_letter = _appendix_root_letter(root_title)
    if root_letter is not None and root_letter != current_letter:
        return True
    return _clause_letter(root_title) == current_letter and level is not None and level <= _section_level(root_title)


def _trim_section_stack_for_heading(title: str, path_stack: list[str]) -> list[str]:
    current_letter = _clause_letter(title)
    if current_letter is None:
        return path_stack
    current_level = _section_level(title)
    trimmed = path_stack.copy()
    while trimmed and _clause_letter(trimmed[-1]) == current_letter and _section_level(trimmed[-1]) >= current_level:
        trimmed.pop()
    return trimmed


def _example_prefix_from_stack(path_stack: list[str]) -> tuple[str, str] | None:
    for title in reversed(path_stack):
        match = re.match(r"^(?:示例|例子|例)([A-Z]?)(\d+)$", _section_prefix(title).rstrip("."))
        if match and match.group(1):
            return match.group(1), match.group(2)
    return None


def _normalize_contextual_heading_title(title: str, path_stack: list[str]) -> str:
    example_prefix = _example_prefix_from_stack(path_stack)
    if example_prefix is None:
        return title
    letter, number = example_prefix
    match = re.match(rf"^{re.escape(number)}(?P<rest>\.\d+(?:\.\d+)*\.?(?:\s+|(?=[（(])).+)$", title)
    if not match:
        return title
    return f"{letter}{number}{match.group('rest')}"


def _contextual_heading_level(title: str, path_stack: list[str], parsed_level: int) -> int:
    prefix = _section_prefix(title)
    if _is_single_numeric_prefix(prefix) and path_stack and _appendix_root_letter(path_stack[0]) is not None:
        return max(parsed_level, 2)
    return _section_level(title) if _is_structured_prefix(prefix) else parsed_level


def _add_context_header(section_path: list[str], body: str) -> str:
    title = section_path[-1] if section_path else "Document"
    prefix = _section_prefix(title)
    header = [
        f"[section] {prefix}",
        f"[title] {title}",
        f"[path] {' > '.join(section_path)}",
        "",
    ]
    return "\n".join(header) + body.strip()


def _is_heading_only_section(title: str, body: str) -> bool:
    lines = [line.strip() for line in body.split("\n") if line.strip()]
    if not lines:
        return True
    if len(lines) > 1:
        return False
    line = re.sub(r"^#{1,6}\s*", "", lines[0]).strip()
    return line == title


def _split_long_section(
    tokenizer: Tokenizer,
    text: str,
    token_limit: int,
    overlap: int,
) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current: list[str] = []

    def token_len(value: str) -> int:
        return len(tokenizer.encode(value))

    for para in paragraphs:
        if token_len(para) > token_limit:
            if current:
                chunks.append("\n\n".join(current).strip())
                current = []
            for part in chunking_by_token_size(
                tokenizer,
                para,
                None,
                False,
                overlap,
                token_limit,
            ):
                chunks.append(part["content"])
            continue
        candidate = "\n\n".join([*current, para]).strip()
        if current and token_len(candidate) > token_limit:
            chunks.append("\n\n".join(current).strip())
            current = [para]
        else:
            current.append(para)

    if current:
        chunks.append("\n\n".join(current).strip())
    return chunks


def chunking_by_standard_markdown(
    tokenizer: Tokenizer,
    content: str,
    split_by_character: str | None = None,
    split_by_character_only: bool = False,
    chunk_overlap_token_size: int = 100,
    chunk_token_size: int = 1200,
) -> list[dict[str, Any]]:
    """Chunk standard-like OCR Markdown by clauses before falling back to token chunks.

    This is the verified LightRAG standard chunker logic adapted to local imports.
    """
    if split_by_character:
        return chunking_by_token_size(
            tokenizer,
            content,
            split_by_character,
            split_by_character_only,
            chunk_overlap_token_size,
            chunk_token_size,
        )

    cleaned = _clean_standard_markdown(content)
    sections = _split_sections(cleaned)
    if len(sections) < 2:
        return chunking_by_token_size(
            tokenizer,
            content,
            split_by_character,
            split_by_character_only,
            chunk_overlap_token_size,
            chunk_token_size,
        )

    results: list[dict[str, Any]] = []
    path_stack: list[str] = []

    for title, body, level in sections:
        if _should_reset_section_stack(title, path_stack, level):
            path_stack = []
        path_stack = _trim_section_stack_for_heading(title, path_stack)
        path_stack = path_stack[: max(0, level - 1)]
        path_stack.append(title)
        section_path = path_stack.copy()
        if _is_heading_only_section(title, body):
            continue

        body_with_context = _add_context_header(section_path, body)
        tokens = len(tokenizer.encode(body_with_context))

        if tokens <= chunk_token_size:
            results.append({"tokens": tokens, "content": body_with_context, "chunk_order_index": len(results)})
            continue

        header_budget = len(tokenizer.encode(_add_context_header([*section_path[:-1], f"{section_path[-1]} / part 1"], "")))
        body_token_limit = max(1, chunk_token_size - header_budget - 20)
        split_parts = _split_long_section(
            tokenizer,
            body,
            body_token_limit,
            min(chunk_overlap_token_size, max(0, body_token_limit // 4)),
        )
        for part_index, part in enumerate(split_parts, start=1):
            part_with_context = _add_context_header(
                [*section_path[:-1], f"{section_path[-1]} / part {part_index}"],
                part,
            )
            part_tokens = len(tokenizer.encode(part_with_context))
            if part_tokens > chunk_token_size:
                logger.warning(
                    "Standard markdown chunk still exceeds token limit: len=%d limit=%d title=%s",
                    part_tokens,
                    chunk_token_size,
                    title,
                )
                raise ChunkTokenLimitExceededError(
                    chunk_tokens=part_tokens,
                    chunk_token_limit=chunk_token_size,
                    chunk_preview=part_with_context[:120],
                )
            results.append({"tokens": part_tokens, "content": part_with_context, "chunk_order_index": len(results)})

    logger.info("Standard markdown chunker produced %d chunks", len(results))
    return results
