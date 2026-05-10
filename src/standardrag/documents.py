from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ParsedStandard:
    id: str
    title: str
    source_path: str
    sections: list["ParsedSection"]


@dataclass(frozen=True)
class ParsedSection:
    id: str
    standard_id: str
    parent_id: str | None
    number: str
    title: str
    level: int
    order_index: int
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str
    standard_id: str
    section_id: str
    order_index: int
    text: str
    text_hash: str
    token_count: int
