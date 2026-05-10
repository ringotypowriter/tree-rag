from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from standardrag.documents import ParsedSection
from standardrag.tree_parser import parse_markdown_tree_standard


@dataclass(frozen=True)
class TreePreview:
    standard_id: str
    sections: list[ParsedSection]
    content: str


def build_tree_preview(
    markdown: str,
    source_path: str = "",
    include_section_text: bool = True,
) -> TreePreview:
    standard = parse_markdown_tree_standard(markdown, source_path=source_path)
    content = render_tree_preview(
        title=f"{standard.title} tree preview",
        source_path=source_path,
        standard_id=standard.id,
        sections=standard.sections,
        include_section_text=include_section_text,
    )
    return TreePreview(standard_id=standard.id, sections=standard.sections, content=content)


def build_tree_preview_file(
    input_path: Path,
    output_path: Path | None = None,
    include_section_text: bool = True,
    source_path: str | None = None,
) -> TreePreview:
    markdown = input_path.read_text(encoding="utf-8")
    preview = build_tree_preview(
        markdown,
        source_path=source_path or str(input_path),
        include_section_text=include_section_text,
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(preview.content, encoding="utf-8")
    return preview


def render_tree_preview(
    title: str,
    source_path: str,
    standard_id: str,
    sections: list[ParsedSection],
    include_section_text: bool = True,
) -> str:
    sections_by_id = {section.id: section for section in sections}
    path_cache: dict[str, str] = {}

    def section_path(section: ParsedSection) -> str:
        if section.id in path_cache:
            return path_cache[section.id]
        parts: list[str] = [f"{section.number} {section.title}"]
        current = section
        while current.parent_id and current.parent_id in sections_by_id:
            current = sections_by_id[current.parent_id]
            parts.append(f"{current.number} {current.title}")
        parts.reverse()
        value = " > ".join(parts)
        path_cache[section.id] = value
        return value

    lines = [
        f"# {title}",
        "",
        "This file contains the exact parse result produced by the numeric tree parser. Each section is a node in the structural tree.",
        "",
        f"- source: `{source_path}`",
        f"- standard_id: `{standard_id}`",
        f"- sections: {len(sections)}",
        "",
        "## Section outline",
        "",
    ]

    for section in sections:
        path = section_path(section)
        lines.append(
            "- "
            + " ".join(
                [
                    f"order={section.order_index}",
                    f"level={section.level}",
                    f"number=`{section.number}`",
                    f"title={section.title}",
                    f"id=`{section.id}`",
                    f"parent=`{section.parent_id or ''}`",
                    f"path=`{path}`",
                    f"chars={len(section.text)}",
                ]
            )
        )

    lines.extend(["", "## Sections", ""])

    for section in sections:
        path = section_path(section)
        lines.extend(
            [
                f"### Section {section.order_index}: {section.id}",
                "",
                f"- standard_id: `{section.standard_id}`",
                f"- number: `{section.number}`",
                f"- title: {section.title}",
                f"- level: {section.level}",
                f"- parent_id: `{section.parent_id or ''}`",
                f"- path: `{path}`",
                "",
            ]
        )
        if include_section_text:
            lines.extend(["```text", section.text, "```", ""])
        else:
            preview = section.text.replace("\n", " ")[:240]
            lines.extend([f"> {preview}", ""])

    return "\n".join(lines).rstrip() + "\n"
