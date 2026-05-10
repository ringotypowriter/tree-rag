from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from standardrag.chunking import create_section_chunks
from standardrag.documents import Chunk, ParsedSection
from standardrag.parser import parse_markdown_standard


@dataclass(frozen=True)
class ChunkPreview:
    standard_id: str
    sections: list[ParsedSection]
    chunks: list[Chunk]
    content: str


def build_chunk_preview(
    markdown: str,
    source_path: str = "",
    chunk_token_size: int = 1200,
    include_chunk_text: bool = True,
) -> ChunkPreview:
    standard = parse_markdown_standard(markdown, source_path=source_path)
    chunks = create_section_chunks(standard.sections, markdown, chunk_token_size=chunk_token_size)
    content = render_chunk_preview(
        title=f"{standard.title} chunker preview",
        source_path=source_path,
        standard_id=standard.id,
        sections=standard.sections,
        chunks=chunks,
        chunk_token_size=chunk_token_size,
        include_chunk_text=include_chunk_text,
    )
    return ChunkPreview(standard_id=standard.id, sections=standard.sections, chunks=chunks, content=content)


def build_chunk_preview_file(
    input_path: Path,
    output_path: Path | None = None,
    chunk_token_size: int = 1200,
    include_chunk_text: bool = True,
    source_path: str | None = None,
) -> ChunkPreview:
    markdown = input_path.read_text(encoding="utf-8")
    preview = build_chunk_preview(
        markdown,
        source_path=source_path or str(input_path),
        chunk_token_size=chunk_token_size,
        include_chunk_text=include_chunk_text,
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(preview.content, encoding="utf-8")
    return preview


def render_chunk_preview(
    title: str,
    source_path: str,
    standard_id: str,
    sections: list[ParsedSection],
    chunks: list[Chunk],
    chunk_token_size: int,
    include_chunk_text: bool = True,
) -> str:
    max_chunk_tokens = max((chunk.token_count for chunk in chunks), default=0)
    lines = [
        f"# {title}",
        "",
        "This file contains the exact chunk text produced by the current chunker. Each fenced block is what downstream extraction/embedding sees as `Chunk.text`.",
        "",
        f"- source: `{source_path}`",
        f"- standard_id: `{standard_id}`",
        f"- sections: {len(sections)}",
        f"- chunks: {len(chunks)}",
        f"- chunk_token_size: {chunk_token_size}",
        f"- max_chunk_tokens: {max_chunk_tokens}",
        "",
        "## Section outline",
        "",
    ]
    lines.extend(_render_section_outline(sections))
    lines.extend(["", "## Chunks", ""])
    for chunk in chunks:
        lines.extend(_render_chunk(chunk, include_chunk_text=include_chunk_text))
    return "\n".join(lines).rstrip() + "\n"


def _render_section_outline(sections: list[ParsedSection]) -> list[str]:
    return [
        "- "
        + " ".join(
            [
                f"order={section.order_index}",
                f"level={section.level}",
                f"number=`{section.number}`",
                f"title={section.title}",
                f"id=`{section.id}`",
                f"parent=`{section.parent_id or ''}`",
                f"chars={len(section.text)}",
            ]
        )
        for section in sections
    ]


def _render_chunk(chunk: Chunk, include_chunk_text: bool) -> list[str]:
    lines = [
        f"### Chunk {chunk.order_index}: {chunk.id}",
        "",
        f"- standard_id: `{chunk.standard_id}`",
        f"- section_id: `{chunk.section_id}`",
        f"- order_index: {chunk.order_index}",
        f"- token_count: {chunk.token_count}",
        f"- text_hash: `{chunk.text_hash}`",
        "",
    ]
    if include_chunk_text:
        lines.extend(["```text", chunk.text, "```", ""])
    else:
        preview = chunk.text.replace("\n", " ")[:240]
        lines.extend([f"> {preview}", ""])
    return lines
