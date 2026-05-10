from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from standardrag.documents import ParsedSection, ParsedStandard
from standardrag.ids import section_id, standard_id_from_title
from standardrag.standard_chunking import _clean_standard_markdown


# Matches numeric clause headings up to 3 levels (X, X.Y, X.Y.Z) in both markdown
# headings and plain text, while allowing OCR-emphasized numbers.
_TREE_HEADING_RE = re.compile(
    r"^\s*(?P<marks>#{1,6})?\s*"  # optional markdown heading marks
    r"(?:\*\*)?"  # optional bold opener around the number
    r"(?P<number>\d+(?:\.\d+){0,2})"  # up to 3 numeric levels
    r"\.?"  # optional trailing dot
    r"(?:\*\*)?"  # optional bold closer
    r"\s+"  # whitespace between number and title
    r"(?P<title>\S.+?)\s*$",
)


@dataclass
class _Draft:
    number: str
    title: str
    level: int
    order_index: int
    parent_id: str | None
    lines: list[str]


def parse_markdown_tree_standard(markdown: str, source_path: str = "") -> ParsedStandard:
    title = _find_title(source_path)
    standard_id = standard_id_from_title(title)
    cleaned = _clean_standard_markdown(markdown)
    sections = _split_tree_sections(cleaned, standard_id)
    return ParsedStandard(id=standard_id, title=title, source_path=source_path, sections=sections)


def parse_markdown_tree_file(path: Path) -> ParsedStandard:
    return parse_markdown_tree_standard(path.read_text(encoding="utf-8"), str(path))


def _find_title(source_path: str) -> str:
    stem = Path(source_path).stem if source_path else ""
    if not stem:
        return "Untitled Standard"
    # Normalize common preprocessing suffixes so standard IDs remain stable.
    # Some files may chain suffixes like ".fixed.with_examples".
    suffixes = (".fixed", ".input", ".current", ".with_examples")
    changed = True
    while changed:
        changed = False
        for suffix in suffixes:
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                changed = True
                break
    return stem or "Untitled Standard"


def _split_tree_sections(content: str, standard_id: str) -> list[ParsedSection]:
    lines = content.replace("\r\n", "\n").replace("\r", "\n").split("\n")

    drafts: list[_Draft] = []
    stack: list[_Draft] = []

    seen_by_level: dict[int, set[str]] = {1: set(), 2: set(), 3: set()}

    def flush_until(level: int) -> None:
        nonlocal stack
        while stack and stack[-1].level >= level:
            drafts.append(stack.pop())

    for raw_line in lines:
        line = raw_line.rstrip("\n")
        stripped = line.strip()
        match = _TREE_HEADING_RE.match(stripped) if stripped else None

        if match is None:
            if stack:
                stack[-1].lines.append(line)
            continue

        number = match.group("number").rstrip(".")
        title = match.group("title").strip()
        level = number.count(".") + 1
        has_mark = bool(match.group("marks"))

        # Ignore headings deeper than 3 levels; keep as body text.
        if level > 3:
            if stack:
                stack[-1].lines.append(line)
            continue

        # Avoid promoting list-like duplicates such as "1. ..." inside section 1.
        # If the same number has already appeared at this level, only accept it when
        # it is explicitly marked as a markdown heading.
        if number in seen_by_level[level] and not has_mark:
            if stack:
                stack[-1].lines.append(line)
            continue

        flush_until(level)

        parent_id = stack[-1].id if stack else None  # type: ignore[attr-defined]
        current_section_id = section_id(standard_id, number)

        draft = _Draft(
            number=number,
            title=title,
            level=level,
            order_index=len(drafts) + len(stack),
            parent_id=parent_id,
            lines=[line],
        )
        # stash id dynamically for parent lookup (keeps ParsedSection construction simple)
        setattr(draft, "id", current_section_id)

        stack.append(draft)
        seen_by_level[level].add(number)

    flush_until(1)

    drafts_sorted = sorted(drafts, key=lambda d: d.order_index)

    sections: list[ParsedSection] = []
    for draft in drafts_sorted:
        current_section_id = getattr(draft, "id")
        text = "\n".join(draft.lines).strip()
        sections.append(
            ParsedSection(
                id=current_section_id,
                standard_id=standard_id,
                parent_id=draft.parent_id,
                number=draft.number,
                title=draft.title,
                level=draft.level,
                order_index=draft.order_index,
                text=text,
            )
        )

    return sections
