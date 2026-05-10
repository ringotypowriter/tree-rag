from __future__ import annotations

import re

from standardrag.documents import Chunk, ParsedSection
from standardrag.ids import chunk_id, text_hash
from standardrag.standard_chunking import TiktokenTokenizer, chunking_by_standard_markdown


def create_section_chunks(
    sections: list[ParsedSection],
    source_markdown: str,
    chunk_token_size: int = 1200,
    chunk_overlap_token_size: int = 100,
) -> list[Chunk]:
    tokenizer = TiktokenTokenizer()
    raw_chunks = chunking_by_standard_markdown(
        tokenizer,
        source_markdown,
        chunk_overlap_token_size=chunk_overlap_token_size,
        chunk_token_size=chunk_token_size,
    )
    section_by_number = {section.number: section for section in sections}
    section_by_path = {_section_path(section): section for section in sections if _section_path(section)}
    chunks: list[Chunk] = []
    for raw in raw_chunks:
        order_index = int(raw["chunk_order_index"])
        text = str(raw["content"]).strip()
        prefix = _chunk_section_prefix(text)
        path = _chunk_path(text)
        section = section_by_path.get(path) if path else None
        if section is None:
            section = _section_for_prefix(prefix, section_by_number)
        if section is None:
            section = _section_for_text(text, sections)
        if section is None:
            raise ValueError(f"standard chunk could not be mapped to a parsed section: {prefix}")
        chunks.append(
            Chunk(
                id=chunk_id(section.id, order_index),
                standard_id=section.standard_id,
                section_id=section.id,
                order_index=order_index,
                text=text,
                text_hash=text_hash(text),
                token_count=int(raw["tokens"]),
            )
        )
    return chunks


def estimate_token_count(text: str) -> int:
    return max(1, len(text) // 4)


def _chunk_section_prefix(text: str) -> str:
    match = re.search(r"^\[section\]\s+(.+?)\s*$", text, re.MULTILINE)
    if not match:
        return ""
    return match.group(1).strip().rstrip(".")


def _chunk_path(text: str) -> str:
    match = re.search(r"^\[path\]\s+(.+?)\s*$", text, re.MULTILINE)
    return match.group(1).strip() if match else ""


def _section_path(section: ParsedSection) -> str:
    match = re.search(r"^\[path\]\s+(.+?)\s*$", section.text, re.MULTILINE)
    return match.group(1).strip() if match else ""


def _section_for_prefix(prefix: str, section_by_number: dict[str, ParsedSection]) -> ParsedSection | None:
    current = prefix.rstrip(".")
    while current:
        if current in section_by_number:
            return section_by_number[current]
        if "." not in current:
            return None
        current = current.rsplit(".", 1)[0]
    return None


def _section_for_text(text: str, sections: list[ParsedSection]) -> ParsedSection | None:
    for section in sections:
        if f"{section.number} {section.title}" in text:
            return section
    return sections[0] if sections else None
