from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from standardrag.constants import ARTIFACT_TYPES, LLM_EDGE_TYPES, MODALITIES, SEMANTIC_NODE_TYPES

SemanticNodeType = Literal["concept", "operation", "artifact"]
ArtifactType = Literal[
    "formula",
    "table",
    "figure",
    "report",
    "certificate",
    "reference_document",
    "appendix_example",
    "dataset",
    "checklist",
    "other",
]
LlmEdgeType = Literal[
    "defines",
    "relates_to",
    "same_as",
    "uses",
    "produces",
    "transforms_to",
    "precedes",
    "applies_when",
    "requires",
    "defaults_to",
    "references",
]
Modality = Literal["shall", "should", "may", "must_not", "default", "when_needed", "none"]
GlobalProcedureEdgeType = Literal["precedes", "uses", "produces", "requires"]
DiagnosticSeverity = Literal["warning"]
DiagnosticCode = Literal[
    "missing_operation_anchor",
    "missing_artifact_anchor",
    "missing_local_edge",
    "ambiguous_anchor",
    "cycle_detected",
    "duplicate_or_conflicting_global_edge",
]


class ExtractedNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    local_id: str = Field(min_length=1)
    type: SemanticNodeType
    name: str = Field(min_length=1)
    artifact_type: ArtifactType | None = None
    description: str = ""
    keywords: list[str] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)
    evidence: str = Field(min_length=1)
    section_id: str = Field(min_length=1)

    @field_validator("type")
    @classmethod
    def validate_type(cls, value: str) -> str:
        if value not in SEMANTIC_NODE_TYPES:
            raise ValueError(f"invalid node type: {value}")
        return value

    @field_validator("artifact_type")
    @classmethod
    def validate_artifact_type(cls, value: str | None) -> str | None:
        if value is not None and value not in ARTIFACT_TYPES:
            raise ValueError(f"invalid artifact type: {value}")
        return value


class NodeExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    section_id: str
    chunk_id: str
    nodes: list[ExtractedNode]


class ExtractedEdge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str = Field(min_length=1)
    target: str = Field(min_length=1)
    edge_type: LlmEdgeType
    label: str = ""
    description: str = ""
    evidence: str = Field(min_length=1)
    condition_text: str = ""
    modality: Modality = "none"
    default_value: str = ""
    via: str = ""
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("edge_type")
    @classmethod
    def validate_edge_type(cls, value: str) -> str:
        if value not in LLM_EDGE_TYPES:
            raise ValueError(f"invalid edge type: {value}")
        return value

    @field_validator("modality")
    @classmethod
    def validate_modality(cls, value: str) -> str:
        if value not in MODALITIES:
            raise ValueError(f"invalid modality: {value}")
        return value


class EdgeExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    section_id: str
    chunk_id: str
    edges: list[ExtractedEdge]

    def validate_references(self, local_ids: set[str]) -> None:
        allowed = set(local_ids)
        allowed.add(self.section_id)
        for edge in self.edges:
            if edge.source not in allowed:
                raise ValueError(f"edge source is not in extracted nodes or current section: {edge.source}")
            if edge.target not in allowed:
                raise ValueError(f"edge target is not in extracted nodes or current section: {edge.target}")
            if edge.via and edge.via not in allowed:
                raise ValueError(f"edge via is not in extracted nodes or current section: {edge.via}")


class GlobalProcedureEdge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str = Field(min_length=1)
    target: str = Field(min_length=1)
    edge_type: GlobalProcedureEdgeType
    label: str = ""
    description: str = ""
    evidence: str = Field(min_length=1)
    condition_text: str = ""
    modality: Modality = "none"
    default_value: str = ""
    via: str = ""
    extra: dict[str, Any] = Field(default_factory=dict)


class ExtractionDiagnostic(BaseModel):
    model_config = ConfigDict(extra="forbid")

    severity: DiagnosticSeverity = "warning"
    code: DiagnosticCode
    section_id: str = ""
    message: str = Field(min_length=1)
    expected: dict[str, Any] = Field(default_factory=dict)
    attempted_relation: dict[str, Any] = Field(default_factory=dict)
    evidence: dict[str, Any] = Field(default_factory=dict)
    repair_hint: dict[str, Any] = Field(default_factory=dict)


class ProcedureStitchingExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    standard_id: str
    edges: list[GlobalProcedureEdge] = Field(default_factory=list)
    diagnostics: list[ExtractionDiagnostic] = Field(default_factory=list)


class SameAsCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_node_id: str
    target_node_id: str
    evidence: str = Field(min_length=1)
    description: str = ""


class SameAsExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    section_id: str
    chunk_id: str
    same_as: list[SameAsCandidate]


def parse_json_object(text: str) -> dict:
    stripped = text.strip().removeprefix("\ufeff").strip()
    try:
        return _load_json_object(stripped)
    except json.JSONDecodeError:
        pass

    candidates = _fenced_json_candidates(stripped)
    candidates.extend(_balanced_json_object_candidates(stripped))
    last_error: json.JSONDecodeError | None = None
    for candidate in candidates:
        try:
            return _load_json_object(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    raise json.JSONDecodeError("no JSON object found", stripped, 0)


def _load_json_object(text: str) -> dict:
    try:
        loaded = json.loads(text)
    except json.JSONDecodeError:
        loaded = json.loads(_strip_trailing_json_commas(_strip_json_comments(text)))
    if not isinstance(loaded, dict):
        raise ValueError("LLM response JSON root must be an object")
    return loaded


def _fenced_json_candidates(text: str) -> list[str]:
    return [match.group(1).strip() for match in re.finditer(r"```[A-Za-z0-9_-]*\s*(.*?)\s*```", text, re.DOTALL)]


def _balanced_json_object_candidates(text: str) -> list[str]:
    candidates: list[str] = []
    depth = 0
    start: int | None = None
    in_string = False
    escape = False
    for index, char in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
            continue
        if char == "{":
            if depth == 0:
                start = index
            depth += 1
            continue
        if char == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                candidates.append(text[start : index + 1])
                start = None
    return candidates


def _strip_json_comments(text: str) -> str:
    result: list[str] = []
    index = 0
    in_string = False
    escape = False
    while index < len(text):
        char = text[index]
        next_char = text[index + 1] if index + 1 < len(text) else ""
        if in_string:
            result.append(char)
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            result.append(char)
            index += 1
            continue
        if char == "/" and next_char == "/":
            index += 2
            while index < len(text) and text[index] not in "\r\n":
                index += 1
            continue
        if char == "/" and next_char == "*":
            index += 2
            while index + 1 < len(text) and not (text[index] == "*" and text[index + 1] == "/"):
                index += 1
            index += 2
            continue
        result.append(char)
        index += 1
    return "".join(result)


def _strip_trailing_json_commas(text: str) -> str:
    result: list[str] = []
    in_string = False
    escape = False
    index = 0
    while index < len(text):
        char = text[index]
        if in_string:
            result.append(char)
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            result.append(char)
            index += 1
            continue
        if char == ",":
            lookahead = index + 1
            while lookahead < len(text) and text[lookahead].isspace():
                lookahead += 1
            if lookahead < len(text) and text[lookahead] in "}]":
                index += 1
                continue
        result.append(char)
        index += 1
    return "".join(result)
