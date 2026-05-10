from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Protocol

from standardrag.query import EvidenceScope


class QueryRunner(Protocol):
    def query(self, question: str, top_k: int = 8, debug: bool = True, scope: EvidenceScope = "local", hops: int = 3) -> Any:
        ...


def load_query_cases(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        cases = payload.get("cases")
    else:
        cases = payload
    if not isinstance(cases, list):
        raise ValueError("query eval file must be a list or an object with a 'cases' list")
    return [case for case in cases if isinstance(case, dict)]


def evaluate_query_cases(rag: QueryRunner, cases: list[dict[str, Any]]) -> dict[str, Any]:
    results = [_evaluate_case(rag, case) for case in cases]
    passed_count = sum(1 for result in results if result["passed"])
    return {
        "passed": passed_count == len(results),
        "summary": {"total": len(results), "passed": passed_count, "failed": len(results) - passed_count},
        "cases": results,
    }


def _evaluate_case(rag: QueryRunner, case: dict[str, Any]) -> dict[str, Any]:
    question = _required_str(case, "question")
    top_k = int(case.get("top_k", 8))
    scope = _scope_value(case.get("scope", "local"))
    hops = int(case.get("hops", 3))
    result = rag.query(question, top_k=top_k, debug=True, scope=scope, hops=hops)
    payload = result.to_dict(debug=True)
    failures = _check_expectations(payload, case.get("expect", {}))
    debug = payload.get("debug", {}) if isinstance(payload.get("debug"), dict) else {}
    answer_plan = debug.get("answer_plan", {}) if isinstance(debug.get("answer_plan"), dict) else {}
    bundle = debug.get("evidence_bundle", {}) if isinstance(debug.get("evidence_bundle"), dict) else {}
    return {
        "id": str(case.get("id") or question),
        "question": question,
        "passed": not failures,
        "failures": failures,
        "observed": {
            "primary_view": answer_plan.get("primary_view"),
            "primary_section_id": answer_plan.get("primary_section_id"),
            "facet": bundle.get("facet"),
            "sources": payload.get("sources", []),
        },
    }


def _check_expectations(payload: dict[str, Any], expect: Any) -> list[str]:
    if not isinstance(expect, dict):
        return ["expect must be an object"]
    failures: list[str] = []
    rendered = str(payload.get("rendered", ""))
    debug = payload.get("debug", {}) if isinstance(payload.get("debug"), dict) else {}
    answer_plan = debug.get("answer_plan", {}) if isinstance(debug.get("answer_plan"), dict) else {}
    bundle = debug.get("evidence_bundle", {}) if isinstance(debug.get("evidence_bundle"), dict) else {}
    facet = bundle.get("facet", {}) if isinstance(bundle.get("facet"), dict) else {}
    section_text = _source_section_text(payload, bundle)

    if "primary_view" in expect and answer_plan.get("primary_view") != expect["primary_view"]:
        failures.append(f"primary_view expected {expect['primary_view']}, got {answer_plan.get('primary_view')}")
    if "facet_requested" in expect and facet.get("requested") != expect["facet_requested"]:
        failures.append(f"facet.requested expected {expect['facet_requested']}, got {facet.get('requested')}")
    if "facet_resolved" in expect and facet.get("resolved") != expect["facet_resolved"]:
        failures.append(f"facet.resolved expected {expect['facet_resolved']}, got {facet.get('resolved')}")
    for value in _as_string_list(expect.get("source_sections_include")):
        if value not in section_text:
            failures.append(f"source sections missing: {value}")
    for value in _as_string_list(expect.get("source_sections_exclude")):
        if value in section_text:
            failures.append(f"source sections should exclude: {value}")
    for value in _as_string_list(expect.get("rendered_contains")):
        if value not in rendered:
            failures.append(f"rendered missing substring: {value}")
    for value in _as_string_list(expect.get("rendered_excludes")):
        if value in rendered:
            failures.append(f"rendered should exclude substring: {value}")
    return failures


def _source_section_text(payload: dict[str, Any], bundle: dict[str, Any]) -> str:
    parts: list[str] = []
    for source in payload.get("sources", []):
        if isinstance(source, dict):
            parts.extend(str(source.get(key, "")) for key in ["section_id", "label"])
    for section in bundle.get("sections", []) if isinstance(bundle.get("sections"), list) else []:
        if isinstance(section, dict):
            parts.extend(str(section.get(key, "")) for key in ["id", "number", "title"])
    return "\n".join(parts)


def _scope_value(value: Any) -> EvidenceScope:
    if value == "full":
        return "full"
    return "local"


def _required_str(case: dict[str, Any], key: str) -> str:
    value = case.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"query eval case requires non-empty string field: {key}")
    return value


def _as_string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)]
