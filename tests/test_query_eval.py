from __future__ import annotations

from standardrag.query import EvidenceScope, QueryResult
from standardrag.query_eval import evaluate_query_cases


class FakeRAG:
    def __init__(self):
        self.calls: list[tuple[str, int, EvidenceScope, int]] = []

    def query(self, question: str, top_k: int = 8, debug: bool = True, scope: EvidenceScope = "local", hops: int = 3):
        assert debug is True
        assert question == "如何进行B类评定"
        self.calls.append((question, top_k, scope, hops))
        return QueryResult(
            query=question,
            rendered="# Concept from source text\n\n## B 类评定\n\nSource text:\n> B 类评定是用不同于 A 类评定的方法。",
            sources=[{"section_id": "section::CNAS::B.15", "label": "CNAS B.15", "chunk_ids": ["chunk::1"]}],
            debug={
                "answer_plan": {"primary_view": "concept_definition", "primary_anchor_id": "node::b", "primary_section_id": "section::CNAS::B.15"},
                "evidence_bundle": {
                    "facet": {"requested": "procedure", "resolved": "definition"},
                    "sections": [{"id": "section::CNAS::B.15", "number": "B.15"}],
                    "chunks": [{"id": "chunk::1", "section_id": "section::CNAS::B.15", "text": "B 类评定是用不同于 A 类评定的方法。"}],
                },
            },
        )


def test_evaluate_query_cases_reports_passes_and_failures():
    rag = FakeRAG()
    report = evaluate_query_cases(
        rag,
        [
            {
                "id": "b_type_procedure",
                "question": "如何进行B类评定",
                "top_k": 4,
                "scope": "full",
                "hops": 2,
                "expect": {
                    "primary_view": "concept_definition",
                    "facet_resolved": "definition",
                    "source_sections_include": ["B.15"],
                    "source_sections_exclude": ["A7"],
                    "rendered_contains": ["B 类评定是用不同于 A 类评定的方法"],
                    "rendered_excludes": ["A 类评估"],
                },
            },
            {
                "id": "bad_case",
                "question": "如何进行B类评定",
                "expect": {"rendered_contains": ["不存在的文本"]},
            },
        ],
    )

    assert report["passed"] is False
    assert report["summary"] == {"total": 2, "passed": 1, "failed": 1}
    assert report["cases"][0]["passed"] is True
    assert report["cases"][1]["passed"] is False
    assert report["cases"][1]["failures"] == ["rendered missing substring: 不存在的文本"]
    assert rag.calls == [("如何进行B类评定", 4, "full", 2), ("如何进行B类评定", 8, "local", 3)]
