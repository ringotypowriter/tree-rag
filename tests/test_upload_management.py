from __future__ import annotations

from standardrag.service import StandardRAG
from standardrag.vector_store import MemoryVectorStore

from fakes import FakeLLM


def test_uploaded_markdown_is_saved_and_ingested(store, vector_store, embedder, fixture_markdown):
    service = StandardRAG(store, vector_store=vector_store, llm=FakeLLM(), embedder=embedder)

    result = service.ingest_uploaded_markdown("uploaded-standard.md", fixture_markdown.encode("utf-8"))
    standards = service.list_standards()
    upload_status = service.ingest_status()

    assert result.standard_id == standards[0]["id"]
    assert standards[0]["source_path"].endswith(".md")
    assert upload_status[0]["section_count"] == 6
    assert upload_status[0]["job_counts"]["done"] > 0


def test_uploaded_document_requires_markdown_extension(store, vector_store, embedder, fixture_markdown):
    service = StandardRAG(store, vector_store=vector_store, llm=FakeLLM(), embedder=embedder)

    try:
        service.ingest_uploaded_markdown("standard.txt", fixture_markdown.encode("utf-8"))
    except ValueError as exc:
        assert "Markdown" in str(exc)
    else:
        raise AssertionError("non-Markdown upload should fail")


def test_ingest_options_can_disable_global_stitching_from_web_entrypoints(store, vector_store, embedder, fixture_markdown):
    llm = FakeLLM()
    service = StandardRAG(store, vector_store=vector_store, llm=llm, embedder=embedder)

    service.ingest_markdown(
        fixture_markdown,
        source_path="fixture.md",
        global_stitching=False,
        extract_workers=1,
        chunk_max_chars=5000,
    )

    assert not any("procedure_stitching" in prompt for prompt in llm.calls)


def test_ingest_options_can_replace_existing_standard_and_vectors(store, vector_store, embedder, fixture_markdown):
    service = StandardRAG(store, vector_store=vector_store, llm=FakeLLM(), embedder=embedder)

    first = service.ingest_markdown(fixture_markdown, source_path="fixture.md")
    assert vector_store.rows
    second = service.ingest_markdown(fixture_markdown, source_path="fixture.md", replace_existing=True)

    assert second.standard_id == first.standard_id
    assert len(service.list_standards()) == 1
    assert all(row["standard_id"] == first.standard_id for row in vector_store.rows.values())


def test_reindex_standard_rebuilds_vectors_without_reingesting_graph(store, vector_store, embedder, fixture_markdown):
    llm = FakeLLM()
    service = StandardRAG(store, vector_store=vector_store, llm=llm, embedder=embedder)
    result = service.ingest_markdown(fixture_markdown, source_path="fixture.md")
    original_llm_calls = len(llm.calls)
    original_node_count = len(store.list_nodes(standard_id=result.standard_id))
    vector_store.delete_by_standard(result.standard_id)

    reindex_result = service.reindex_standard(result.standard_id)

    assert reindex_result["standard_id"] == result.standard_id
    assert reindex_result["deleted_vectors"] == 0
    assert reindex_result["indexed_count"] > 0
    assert len(llm.calls) == original_llm_calls
    assert len(store.list_nodes(standard_id=result.standard_id)) == original_node_count
    assert all(row["standard_id"] == result.standard_id for row in vector_store.rows.values())
