from __future__ import annotations

from pathlib import Path

from standardrag.chunk_preview import build_chunk_preview, build_chunk_preview_file


def test_chunk_preview_contains_outline_and_exact_chunk_text():
    markdown = """```markdown
# 1 Scope

Text for scope.

# 2 Procedure

Do the work.
```
"""

    preview = build_chunk_preview(markdown, source_path="Demo-Standard.md", chunk_token_size=1200)

    assert preview.standard_id == "standard::Demo-Standard"
    assert "- sections: 2" in preview.content
    assert "- chunks: 2" in preview.content
    assert "## Section outline" in preview.content
    assert "number=`1` title=Scope" in preview.content
    assert "### Chunk 0:" in preview.content
    assert "```text\n[section] 1" in preview.content
    assert "Text for scope." in preview.content


def test_chunk_preview_file_writes_output(tmp_path: Path):
    input_path = tmp_path / "input.md"
    output_path = tmp_path / "preview.md"
    input_path.write_text("# Demo\n\n# 1 First\n\nBody.\n", encoding="utf-8")

    preview = build_chunk_preview_file(input_path, output_path=output_path, include_chunk_text=False)

    assert output_path.read_text(encoding="utf-8") == preview.content
    assert "## Chunks" in preview.content
    assert "```text" not in preview.content
    assert "> [section] 1" in preview.content
