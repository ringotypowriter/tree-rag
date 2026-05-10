from __future__ import annotations

from standardrag.cache import build_cache_key
from standardrag.ingest import Ingestor

from fakes import FakeLLM


def test_cache_key_invalidation_by_prompt_version_model_and_text_hash():
    base = {
        "prompt_version": "node-v1",
        "standard_id": "standard::s",
        "section_id": "section::s::1",
        "chunk_id": "chunk::s::1::0",
        "chunk_text_hash": "abc",
        "phase": "nodes",
        "model": "qwen3.6-plus",
    }

    original = build_cache_key(**base)

    assert build_cache_key(**{**base, "prompt_version": "node-v2"}) != original
    assert build_cache_key(**{**base, "model": "other-model"}) != original
    assert build_cache_key(**{**base, "chunk_text_hash": "def"}) != original


def test_checkpoint_resume_retries_failed_chunk_without_rerunning_successful_chunks(
    store,
    vector_store,
    embedder,
    fixture_markdown,
):
    failing_llm = FakeLLM(fail_first_nodes_for="::0")
    ingestor = Ingestor(
        store,
        vector_store,
        failing_llm,
        embedder,
        extract_workers=1,
        retry_max_attempts=1,
        retry_backoff_seconds=0,
        chunk_max_chars=5000,
    )
    first = ingestor.ingest_markdown(fixture_markdown, source_path="jjf.md")
    first_call_count = len(failing_llm.calls)

    assert first.failed_jobs
    assert any(job["phase"] == "nodes" and job["status"] == "failed" for job in first.failed_jobs)

    recovered_llm = FakeLLM()
    resumed = Ingestor(
        store,
        vector_store,
        recovered_llm,
        embedder,
        extract_workers=1,
        retry_max_attempts=1,
        retry_backoff_seconds=0,
        chunk_max_chars=5000,
    ).ingest_markdown(fixture_markdown, source_path="jjf.md")

    assert resumed.failed_jobs == []
    assert len(recovered_llm.calls) < first_call_count
    assert all(store.get_job(chunk["id"], "nodes")["status"] == "done" for chunk in store.list_chunks())


def test_interrupted_running_job_is_reset_and_resumed(
    store,
    vector_store,
    embedder,
    fixture_markdown,
):
    Ingestor(
        store,
        vector_store,
        FakeLLM(),
        embedder,
        extract_workers=1,
        retry_max_attempts=1,
        retry_backoff_seconds=0,
        chunk_max_chars=5000,
    ).ingest_markdown(fixture_markdown, source_path="jjf.md")
    chunk = store.list_chunks()[0]
    vector_store.delete_ids([row["id"] for row in vector_store.rows.values() if chunk["id"] in row["id"]])
    store.mark_job_running(chunk["id"], "embedding")

    resumed = Ingestor(
        store,
        vector_store,
        FakeLLM(),
        embedder,
        extract_workers=1,
        retry_max_attempts=1,
        retry_backoff_seconds=0,
        chunk_max_chars=5000,
    ).ingest_markdown(fixture_markdown, source_path="jjf.md")

    assert resumed.incomplete_jobs == []
    assert store.get_job(chunk["id"], "embedding")["status"] == "done"
    assert any(chunk["id"] in row["id"] for row in vector_store.rows.values())


def test_downstream_jobs_wait_for_failed_node_recovery(
    store,
    vector_store,
    embedder,
    fixture_markdown,
):
    first = Ingestor(
        store,
        vector_store,
        FakeLLM(fail_first_nodes_for="::0"),
        embedder,
        extract_workers=1,
        retry_max_attempts=1,
        retry_backoff_seconds=0,
        chunk_max_chars=5000,
    ).ingest_markdown(fixture_markdown, source_path="jjf.md")
    failed_chunk = next(chunk for chunk in store.list_chunks() if store.get_job(chunk["id"], "nodes")["status"] == "failed")

    assert store.get_job(failed_chunk["id"], "edges")["status"] == "pending"
    assert store.get_job(failed_chunk["id"], "same_as")["status"] == "pending"
    assert store.get_job(failed_chunk["id"], "embedding")["status"] == "pending"
    assert any(job["status"] == "pending" for job in first.incomplete_jobs)
    assert not any(failed_chunk["id"] in row["id"] for row in vector_store.rows.values())

    resumed = Ingestor(
        store,
        vector_store,
        FakeLLM(),
        embedder,
        extract_workers=1,
        retry_max_attempts=1,
        retry_backoff_seconds=0,
        chunk_max_chars=5000,
    ).ingest_markdown(fixture_markdown, source_path="jjf.md")

    assert resumed.incomplete_jobs == []
    assert all(
        store.get_job(failed_chunk["id"], phase)["status"] == "done"
        for phase in ("nodes", "edges", "same_as", "embedding")
    )
    assert any(failed_chunk["id"] in row["id"] for row in vector_store.rows.values())
