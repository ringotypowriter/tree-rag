from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import uvicorn

from standardrag.api import create_app
from standardrag.chunk_preview import build_chunk_preview_file
from standardrag.tree_preview import build_tree_preview_file
from standardrag.query_eval import evaluate_query_cases, load_query_cases
from standardrag.tree_ingest import TreeIngestor
from standardrag.tree_query import TreeQueryService
from standardrag.tree_query_eval import evaluate_tree_golden_cases, load_golden_cases
from standardrag.service import StandardRAG


def main() -> None:
    parser = argparse.ArgumentParser(prog="standardrag")
    subcommands = parser.add_subparsers(dest="command", required=True)

    subcommands.add_parser("init-db")

    ingest = subcommands.add_parser("ingest")
    ingest.add_argument("path")

    ingest_tree = subcommands.add_parser("ingest-tree")
    ingest_tree.add_argument("path")
    ingest_tree.add_argument("--replace-existing", action="store_true")
    ingest_tree.add_argument("--max-chunk-tokens", type=int, default=1200)
    ingest_tree.add_argument("--overlap-tokens", type=int, default=100)
    ingest_tree.add_argument("--drop-heading", action="store_true", help="Drop the section heading line from chunk text")

    preview_chunks = subcommands.add_parser("preview-chunks")
    preview_chunks.add_argument("path")
    preview_chunks.add_argument("--output", "-o")
    preview_chunks.add_argument("--source-path", help="Source path used for parser identity/metadata; defaults to input path")
    preview_chunks.add_argument("--chunk-token-size", type=int, default=1200)
    preview_chunks.add_argument("--summary-only", action="store_true")

    preview_tree = subcommands.add_parser("preview-tree")
    preview_tree.add_argument("path")
    preview_tree.add_argument("--output", "-o")
    preview_tree.add_argument("--source-path", help="Source path used for parser identity/metadata; defaults to input path")
    preview_tree.add_argument("--summary-only", action="store_true")

    query = subcommands.add_parser("query")
    query.add_argument("question")

    query_tree = subcommands.add_parser("query-tree")
    query_tree.add_argument("question")
    query_tree.add_argument("--standard-id", default=None)
    query_tree.add_argument("--top-k", type=int, default=8)
    query_tree.add_argument("--pretty", action="store_true")
    query.add_argument("--top-k", type=int, default=8)
    query.add_argument("--debug", action="store_true")
    query.add_argument("--scope", choices=["local", "full"], default="local")
    query.add_argument("--hops", type=int, default=3)
    query.add_argument("--procedure-scope", choices=["local", "full"], default=None, help="Deprecated alias for --scope")

    eval_queries = subcommands.add_parser("eval-queries")
    eval_queries.add_argument("path", help="JSON file containing query evaluation cases")
    
    eval_tree = subcommands.add_parser("eval-tree-golden")
    eval_tree.add_argument("path", help="JSON file containing tree golden query cases")
    eval_tree.add_argument("--top-k", type=int, default=8)
    eval_tree.add_argument("--pretty", action="store_true")
    eval_tree.add_argument("--no-fail", action="store_true")
    eval_queries.add_argument("--pretty", action="store_true", help="Pretty-print JSON output")
    eval_queries.add_argument("--no-fail", action="store_true", help="Return exit code 0 even when cases fail")

    api = subcommands.add_parser("api")
    api.add_argument("--host", default="127.0.0.1")
    api.add_argument("--port", type=int, default=8000)

    dev = subcommands.add_parser("dev")
    dev.add_argument("--api-host", default="127.0.0.1")
    dev.add_argument("--api-port", type=int, default=8000)
    dev.add_argument("--ui-host", default="127.0.0.1")
    dev.add_argument("--ui-port", type=int, default=8501)

    delete = subcommands.add_parser("delete-standard")
    delete.add_argument("standard_id")
    delete.add_argument("--keep-generated", action="store_true")
    delete.add_argument("--delete-source-file", action="store_true")

    reindex_standard = subcommands.add_parser("reindex-standard")
    reindex_standard.add_argument("standard_id")

    subcommands.add_parser("reindex-dirty")

    args = parser.parse_args()
    logging.basicConfig(
        level=getattr(logging, os.getenv("STANDARDRAG_LOG_LEVEL", "INFO").upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    rag = StandardRAG.from_env(require_clients=False)

    if args.command == "init-db":
        rag.init_db()
        print(json.dumps({"ok": True, "db_path": str(rag.store.path)}, ensure_ascii=False))
    elif args.command == "ingest":
        result = rag.ingest_file(Path(args.path))
        print(json.dumps(result.__dict__, ensure_ascii=False, indent=2))
    elif args.command == "ingest-tree":
        rag.ensure_runtime_clients(require_llm=False)
        if rag.vector_store is None or rag.embedder is None:
            raise RuntimeError("runtime clients were not initialized")
        ingestor = TreeIngestor(
            rag.store,
            rag.vector_store,
            rag.embedder,
            max_chunk_tokens=args.max_chunk_tokens,
            overlap_tokens=args.overlap_tokens,
            include_section_heading_in_chunk=not args.drop_heading,
        )
        result = ingestor.ingest_file(Path(args.path), replace_existing=args.replace_existing)
        print(json.dumps(result.__dict__, ensure_ascii=False, indent=2))
    elif args.command == "preview-chunks":
        output_path = Path(args.output) if args.output else None
        preview = build_chunk_preview_file(
            Path(args.path),
            output_path=output_path,
            chunk_token_size=args.chunk_token_size,
            include_chunk_text=not args.summary_only,
            source_path=args.source_path,
        )
        if output_path:
            print(
                json.dumps(
                    {
                        "ok": True,
                        "output": str(output_path),
                        "standard_id": preview.standard_id,
                        "sections": len(preview.sections),
                        "chunks": len(preview.chunks),
                        "max_chunk_tokens": max((chunk.token_count for chunk in preview.chunks), default=0),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            print(preview.content, end="")
    elif args.command == "preview-tree":
        output_path = Path(args.output) if args.output else None
        preview = build_tree_preview_file(
            Path(args.path),
            output_path=output_path,
            include_section_text=not args.summary_only,
            source_path=args.source_path,
        )
        if output_path:
            print(
                json.dumps(
                    {
                        "ok": True,
                        "output": str(output_path),
                        "standard_id": preview.standard_id,
                        "sections": len(preview.sections),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            print(preview.content, end="")
    elif args.command == "query":
        result = rag.query(args.question, top_k=args.top_k, debug=args.debug, scope=args.procedure_scope or args.scope, hops=args.hops)
        print(json.dumps(result.to_dict(debug=args.debug), ensure_ascii=False, indent=2))
    elif args.command == "query-tree":
        rag.ensure_runtime_clients(require_llm=False)
        if rag.vector_store is None or rag.embedder is None:
            raise RuntimeError("runtime clients were not initialized")
        rag.store.init_db()
        result = TreeQueryService(rag.store, rag.vector_store, rag.embedder).query(args.question, standard_id=args.standard_id, top_k=args.top_k)
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2 if args.pretty else None))
    elif args.command == "eval-queries":
        report = evaluate_query_cases(rag, load_query_cases(Path(args.path)))
        print(json.dumps(report, ensure_ascii=False, indent=2 if args.pretty else None))
        if not report["passed"] and not args.no_fail:
            raise SystemExit(1)
    elif args.command == "eval-tree-golden":
        rag.ensure_runtime_clients(require_llm=False)
        if rag.vector_store is None or rag.embedder is None:
            raise RuntimeError("runtime clients were not initialized")
        rag.store.init_db()
        report = evaluate_tree_golden_cases(rag.store, rag.vector_store, rag.embedder, load_golden_cases(Path(args.path)), top_k=args.top_k)
        print(json.dumps(report, ensure_ascii=False, indent=2 if args.pretty else None))
        if not report["passed"] and not args.no_fail:
            raise SystemExit(1)
    elif args.command == "api":
        uvicorn.run(create_app(rag), host=args.host, port=args.port)
    elif args.command == "dev":
        run_dev(args.api_host, args.api_port, args.ui_host, args.ui_port)
    elif args.command == "delete-standard":
        result = rag.delete_standard(
            args.standard_id,
            delete_generated_entries=not args.keep_generated,
            delete_source_file=args.delete_source_file,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "reindex-standard":
        print(json.dumps(rag.reindex_standard(args.standard_id), ensure_ascii=False, indent=2))
    elif args.command == "reindex-dirty":
        print(json.dumps(rag.reindex_dirty(), ensure_ascii=False, indent=2))
    else:
        parser.error(f"unknown command: {args.command}")


def run_dev(api_host: str, api_port: int, ui_host: str, ui_port: int) -> None:
    env = os.environ.copy()
    env["STANDARDRAG_API_URL"] = f"http://{api_host}:{api_port}"
    api_cmd = [
        sys.executable,
        "-m",
        "standardrag.cli",
        "api",
        "--host",
        api_host,
        "--port",
        str(api_port),
    ]
    ui_cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "src/standardrag/ui.py",
        "--server.address",
        ui_host,
        "--server.port",
        str(ui_port),
    ]
    print(f"API: http://{api_host}:{api_port}")
    print(f"UI:  http://{ui_host}:{ui_port}")
    processes = [
        subprocess.Popen(api_cmd, env=env, start_new_session=True),
        subprocess.Popen(ui_cmd, env=env, start_new_session=True),
    ]
    try:
        while all(process.poll() is None for process in processes):
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for process in processes:
            _terminate_process_group(process, signal.SIGTERM)
        for process in processes:
            if process.poll() is None:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    _terminate_process_group(process, signal.SIGKILL)


def _terminate_process_group(process: subprocess.Popen, sig: signal.Signals) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        return
    except OSError:
        if sig == signal.SIGTERM:
            process.terminate()
        else:
            process.kill()


if __name__ == "__main__":
    main()
