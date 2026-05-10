from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from standardrag.db import SQLiteStore
from standardrag.embeddings import EmbeddingClient
from standardrag.tree_query import TreeQueryService
from standardrag.vector_store import VectorStore


@dataclass(frozen=True)
class ExpectedTarget:
    standard: str
    expect_section_numbers_any: list[str]
    must_contain_all: list[str]
    must_contain_any: list[str]
    # Optional ranking expectation on the final returned hits list (1-based position).
    # When set, the case only passes if at least one expected section appears within this rank.
    expect_rank_max: int | None = None


@dataclass(frozen=True)
class GoldenCase:
    id: str
    question: str
    expected_any: list[ExpectedTarget]


def load_golden_cases(path: Path) -> list[GoldenCase]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError("golden cases JSON must be a list")

    cases: list[GoldenCase] = []
    for raw in payload:
        case_id = str(raw["id"])
        question = str(raw["question"])

        if "expected_any" in raw:
            expected_any = [
                ExpectedTarget(
                    standard=str(item.get("standard") or ""),
                    expect_section_numbers_any=list(item.get("expect_section_numbers_any") or []),
                    must_contain_all=list(item.get("must_contain_all") or []),
                    must_contain_any=list(item.get("must_contain_any") or []),
                    expect_rank_max=(int(item["expect_rank_max"]) if item.get("expect_rank_max") is not None else None),
                )
                for item in (raw.get("expected_any") or [])
            ]
        else:
            # Backward compatible format (v0)
            expected_any = [
                ExpectedTarget(
                    standard=str(raw.get("standard") or ""),
                    expect_section_numbers_any=list(raw.get("expect_section_numbers_any") or []),
                    must_contain_all=list(raw.get("must_contain_all") or []),
                    must_contain_any=list(raw.get("must_contain_any") or []),
                    expect_rank_max=(int(raw["expect_rank_max"]) if raw.get("expect_rank_max") is not None else None),
                )
            ]

        if not expected_any:
            raise ValueError(f"golden case {case_id} has no expected targets")

        cases.append(GoldenCase(id=case_id, question=question, expected_any=expected_any))

    return cases


def evaluate_tree_golden_cases(
    store: SQLiteStore,
    vector_store: VectorStore,
    embedder: EmbeddingClient,
    cases: list[GoldenCase],
    *,
    top_k: int = 8,
) -> dict[str, Any]:
    service = TreeQueryService(store, vector_store, embedder)
    standards = store.list_standards()
    standard_id_by_hint = {standard["id"].split("::", 1)[-1]: standard["id"] for standard in standards}

    results: list[dict[str, Any]] = []
    passed = True

    def resolve_standard_id(hint: str) -> str | None:
        if not hint:
            return None
        return standard_id_by_hint.get(hint)

    for case in cases:
        target_standard_ids = {resolve_standard_id(target.standard) for target in case.expected_any}
        target_standard_ids.discard(None)
        query_standard_id = next(iter(target_standard_ids)) if len(target_standard_ids) == 1 else None

        # Final hits (may include tree context expansion)
        query_result = service.query(case.question, standard_id=query_standard_id, top_k=top_k)


        case_ok = False
        target_reports: list[dict[str, Any]] = []

        for target in case.expected_any:
            standard_id = resolve_standard_id(target.standard)
            hits = [hit for hit in query_result.hits if standard_id is None or hit.standard_id == standard_id]

            hit_numbers = [hit.section_number for hit in hits]
            matched = any(number in target.expect_section_numbers_any for number in hit_numbers)

            # Ranking evaluation on the final returned hits list.
            expected_ranks = [
                (idx + 1)
                for idx, number in enumerate(hit_numbers)
                if number in target.expect_section_numbers_any
            ]
            first_expected_rank = min(expected_ranks) if expected_ranks else None
            rank_ok = True
            if target.expect_rank_max is not None:
                rank_ok = first_expected_rank is not None and first_expected_rank <= target.expect_rank_max

            text_pool = "\n\n".join(hit.text for hit in hits)
            contains_all = all(fragment in text_pool for fragment in target.must_contain_all)
            contains_any = True if not target.must_contain_any else any(fragment in text_pool for fragment in target.must_contain_any)

            ok = matched and contains_all and contains_any and rank_ok
            case_ok = case_ok or ok

            target_reports.append(
                {
                    "standard": target.standard,
                    "standard_id": standard_id,
                    "expected_section_numbers": target.expect_section_numbers_any,
                    "hit_section_numbers": hit_numbers,
                    "matched_expected": matched,
                    "contains_all": contains_all,
                    "contains_any": contains_any,
                    "expect_rank_max": target.expect_rank_max,
                    "first_expected_rank": first_expected_rank,
                    "rank_ok": rank_ok,
                    "passed": ok,
                }
            )

        passed = passed and case_ok
        results.append(
            {
                "id": case.id,
                "question": case.question,
                "top_k": top_k,
                "passed": case_ok,
                "targets": target_reports,
                "hits": query_result.to_dict()["hits"],
            }
        )

    return {"passed": passed, "cases": results}
