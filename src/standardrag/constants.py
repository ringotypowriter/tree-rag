from __future__ import annotations

SEMANTIC_NODE_TYPES = ("concept", "operation", "artifact")
GRAPH_NODE_TYPES = ("standard", "section", *SEMANTIC_NODE_TYPES)

LLM_EDGE_TYPES = (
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
)

STRUCTURAL_EDGE_TYPES = ("contains", "evidenced_by")
EDGE_TYPES = (*STRUCTURAL_EDGE_TYPES, *LLM_EDGE_TYPES)

ARTIFACT_TYPES = (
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
)

MODALITIES = ("shall", "should", "may", "must_not", "default", "when_needed", "none")

JOB_PHASES = ("nodes", "edges", "same_as", "embedding")
JOB_STATUSES = ("pending", "running", "done", "failed")

VECTOR_TABLE_NAME = "standardrag_vectors"
