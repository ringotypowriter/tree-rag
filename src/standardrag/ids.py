from __future__ import annotations

import hashlib
import re


def slugify(value: str) -> str:
    value = value.strip()
    value = re.sub(r"\s+", "-", value)
    value = re.sub(r"[^\w.\-\u4e00-\u9fff]+", "", value)
    return value.strip("-") or "untitled"


def short_hash(value: str, length: int = 12) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def standard_id_from_title(title: str) -> str:
    return f"standard::{slugify(title)}"


def section_id(standard_id: str, number: str) -> str:
    return f"section::{standard_id.removeprefix('standard::')}::{number}"


def chunk_id(section_id_value: str, order_index: int) -> str:
    return f"chunk::{section_id_value.removeprefix('section::')}::{order_index}"


def node_id(chunk_id_value: str, local_id: str) -> str:
    return f"node::{chunk_id_value.removeprefix('chunk::')}::{slugify(local_id)}"


def edge_id(
    chunk_id_value: str,
    source_id: str,
    target_id: str,
    edge_type: str,
    label: str,
) -> str:
    raw = "|".join([chunk_id_value, source_id, target_id, edge_type, label])
    return f"edge::{short_hash(raw, 20)}"


def edit_id(object_type: str, object_id: str, after_json: str, created_at: str) -> str:
    return f"edit::{short_hash('|'.join([object_type, object_id, after_json, created_at]), 20)}"
