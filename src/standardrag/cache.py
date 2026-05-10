from __future__ import annotations

import json

from standardrag.ids import text_hash


def build_cache_key(
    *,
    prompt_version: str,
    standard_id: str,
    section_id: str,
    chunk_id: str,
    chunk_text_hash: str,
    phase: str,
    model: str,
) -> str:
    payload = {
        "prompt_version": prompt_version,
        "standard_id": standard_id,
        "section_id": section_id,
        "chunk_id": chunk_id,
        "chunk_text_hash": chunk_text_hash,
        "phase": phase,
        "model": model,
    }
    return "llm-cache::" + text_hash(json.dumps(payload, sort_keys=True, ensure_ascii=False))
