# tree-rag

Tree-aware retrieval backend for structured standard documents.

This repository contains two retrieval paths:

- **Tree RAG** is the primary path. It parses standard documents into section trees, indexes section-aware chunks, adds ancestor summaries, and retrieves evidence with tree context through `/query-tree`.
- **Legacy StandardRAG** remains in the package for compatibility and comparison. It uses the earlier section-aware chunk + vector/lexical + weak graph path and is not the recommended API for new work.

The query path is deterministic: retrieval and evidence rendering do not call an LLM. LLM calls are used during ingestion for optional structured extraction tasks.

## Install

```bash
uv sync
```

## Configuration

Settings are loaded from a project-root `.env` file and then overridden by process environment variables.

Common paths:

- `STANDARDRAG_DB_PATH`, default `data/standardrag.sqlite`
- `STANDARDRAG_LANCEDB_PATH`, default `data/lancedb`
- `STANDARDRAG_CACHE_DIR`, default `data/cache`

Common model settings:

- `LLM_BINDING`, `LLM_MODEL`
- `EMBEDDING_BINDING`, `EMBEDDING_MODEL`
- `EMBEDDING_DIM`

## Commands

Initialize the database:

```bash
uv run standardrag init-db
```

Preview a document as a section tree:

```bash
uv run standardrag preview-tree tests/fixtures/jjf_1059_1_2012_truncated.md
```

Ingest a document with the Tree RAG path:

```bash
uv run standardrag ingest-tree tests/fixtures/jjf_1059_1_2012_truncated.md --replace-existing
```

Run a Tree RAG query:

```bash
uv run standardrag query-tree "B 类标准不确定度如何评定？" --top-k 8 --pretty
```

Run the API server:

```bash
uv run standardrag api --host 127.0.0.1 --port 8000
```

Run the API server and Streamlit UI together:

```bash
uv run standardrag dev
```

Run tests:

```bash
uv run pytest
```

## API

Primary endpoint:

- `POST /query-tree`

Management and compatibility endpoints:

- `POST /ingest`
- `POST /ingest/upload`
- `GET /ingest/status`
- `POST /query`
- `GET /standards`
- `DELETE /standards/{id}`
- `GET /standards/{standard_id}/sections`
- `GET /graph`
- `GET /evidence/{id}`
- `POST /nodes`, `PUT /nodes/{id}`, `DELETE /nodes/{id}`
- `POST /edges`, `PUT /edges/{id}`, `DELETE /edges/{id}`
- `POST /reindex-dirty`

Example:

```bash
curl -s http://127.0.0.1:8000/query-tree \
  -H 'content-type: application/json' \
  -d '{"question":"B 类标准不确定度如何评定？","top_k":8}' | jq
```

## License

MIT
