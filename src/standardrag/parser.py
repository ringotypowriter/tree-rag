from __future__ import annotations

import re
from pathlib import Path

from standardrag.documents import ParsedSection, ParsedStandard
from standardrag.ids import section_id, short_hash, standard_id_from_title
from standardrag.standard_chunking import (
    _clean_standard_markdown,
    _plain_heading_title,
    _section_prefix,
    _should_reset_section_stack,
    _split_sections,
    _trim_section_stack_for_heading,
)

TITLE_RE = re.compile(r"^#\s+(?P<title>.+?)\s*$")
SECTION_RE = re.compile(r"^(?P<marks>#{1,6})\s+(?P<number>\d+(?:\.\d+)*\.?)\s+(?P<title>.+?)\s*$")
BARE_SECTION_RE = re.compile(r"^(?P<number>\d+(?:\.\d+)*)\s+(?P<title>[^\n]+?)\s*$")


def parse_markdown_standard(markdown: str, source_path: str = "") -> ParsedStandard:
    title = _find_title(markdown, source_path)
    standard_id = standard_id_from_title(title)
    heading_matches = _iter_section_headings(markdown)
    standard_sections = _iter_standard_sections(markdown)
    if standard_sections and (not heading_matches or len(standard_sections) > len(heading_matches)):
        return _parsed_standard_from_standard_sections(title, standard_id, source_path, standard_sections)
    sections: list[ParsedSection] = []
    parent_by_prefix: dict[str, str] = {}

    for order_index, match in enumerate(heading_matches):
        number = str(match["number"])
        heading_title = str(match["title"]).strip()
        level = number.count(".") + 1
        start = int(match["end"])
        end = int(heading_matches[order_index + 1]["start"]) if order_index + 1 < len(heading_matches) else len(markdown)
        body = markdown[start:end].strip()
        text = f"{number} {heading_title}\n\n{body}".strip()
        current_section_id = section_id(standard_id, number)
        parent_id = _parent_id(number, parent_by_prefix)
        sections.append(
            ParsedSection(
                id=current_section_id,
                standard_id=standard_id,
                parent_id=parent_id,
                number=number,
                title=heading_title,
                level=level,
                order_index=order_index,
                text=text,
            )
        )
        parent_by_prefix[number] = current_section_id

    return ParsedStandard(id=standard_id, title=title, source_path=source_path, sections=sections)


def parse_markdown_file(path: Path) -> ParsedStandard:
    return parse_markdown_standard(path.read_text(encoding="utf-8"), str(path))


def _find_title(_markdown: str, source_path: str) -> str:
    """Return the filename stem as the standard title.

    Standard documents are identified by their filename (e.g. CNAS-GL006,
    JJF-1059.1-2012) rather than by guessing from the document content.
    """
    source_stem = Path(source_path).stem if source_path else ""
    if source_stem:
        return source_stem
    return "Untitled Standard"


def _iter_standard_sections(markdown: str) -> list[tuple[str, str, int]]:
    return _split_sections(_clean_standard_markdown(markdown))


def _parsed_standard_from_standard_sections(
    title: str,
    standard_id: str,
    source_path: str,
    standard_sections: list[tuple[str, str, int]],
) -> ParsedStandard:
    sections: list[ParsedSection] = []
    path_stack: list[str] = []
    id_by_path: dict[str, str] = {}
    seen_numbers: set[str] = set()
    for order_index, (heading_title, body, level) in enumerate(standard_sections):
        if _should_reset_section_stack(heading_title, path_stack, level):
            path_stack = []
        path_stack = _trim_section_stack_for_heading(heading_title, path_stack)
        path_stack = path_stack[: max(0, level - 1)]
        path_stack.append(heading_title)
        current_path = " > ".join(path_stack)
        parent_path = " > ".join(path_stack[:-1])
        number = _section_prefix(heading_title).rstrip(".")
        example_match = re.match(r"^(?:示例|例子|例)([A-Z]?\d+)$", number)
        if example_match:
            number = example_match.group(1)
        clean_title = _title_without_number(heading_title, number)
        section_key = number if number not in seen_numbers else f"{number}--{short_hash(current_path, 8)}"
        current_section_id = section_id(standard_id, section_key)
        parent_id = id_by_path.get(parent_path)
        sections.append(
            ParsedSection(
                id=current_section_id,
                standard_id=standard_id,
                parent_id=parent_id,
                number=number,
                title=clean_title,
                level=level,
                order_index=order_index,
                text=f"[path] {current_path}\n{body}".strip(),
            )
        )
        seen_numbers.add(number)
        id_by_path[current_path] = current_section_id
    return ParsedStandard(id=standard_id, title=title, source_path=source_path, sections=sections)


def _title_without_number(title: str, number: str) -> str:
    example_match = re.match(r"^(示例|例子|例)([A-Z]?\d+)$", number)
    if example_match:
        return re.sub(
            rf"^{re.escape(example_match.group(1))}\s*{re.escape(example_match.group(2))}\s*[:：]?\s*",
            "",
            title,
        ).strip() or title
    # number 已被 normalize（如 A4），但 title 仍带中文前缀（如 "示例 A4 ..."）
    prefixed_match = re.match(rf"^(?:示例|例子|例)\s*{re.escape(number)}\s*[:：]?\s*(.*)$", title)
    if prefixed_match:
        return prefixed_match.group(1).strip() or title
    if title.startswith(number):
        return title[len(number) :].lstrip(" .．、") or title
    return title



def _iter_section_headings(markdown: str) -> list[dict[str, str | int]]:
    markdown_matches: list[dict[str, str | int]] = []
    offset = 0
    for line in markdown.splitlines(keepends=True):
        stripped = line.strip()
        match = SECTION_RE.match(stripped)
        if match is not None:
            markdown_matches.append(
                {
                    "start": offset,
                    "end": offset + len(line),
                    "number": match.group("number"),
                    "title": match.group("title"),
                }
            )
        offset += len(line)
    if markdown_matches:
        return markdown_matches

    matches: list[dict[str, str | int]] = []
    offset = 0
    for line in markdown.splitlines(keepends=True):
        stripped = line.strip()
        match = None
        if match is None:
            bare_match = BARE_SECTION_RE.match(stripped)
            match = bare_match if bare_match and _looks_like_section_title(stripped) else None
        if match is not None:
            matches.append(
                {
                    "start": offset,
                    "end": offset + len(line),
                    "number": match.group("number"),
                    "title": match.group("title"),
                }
            )
        offset += len(line)
    return matches


def _looks_like_section_title(line: str) -> bool:
    return _plain_heading_title(line) is not None


def _parent_id(number: str, parent_by_prefix: dict[str, str]) -> str | None:
    parts = number.split(".")
    while len(parts) > 1:
        parts.pop()
        parent_number = ".".join(parts)
        if parent_number in parent_by_prefix:
            return parent_by_prefix[parent_number]
    return None
