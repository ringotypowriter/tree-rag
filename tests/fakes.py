from __future__ import annotations

import re


class FakeLLM:
    def __init__(self, fail_first_nodes_for: str | None = None):
        self.model = "fake-llm"
        self.calls: list[str] = []
        self.fail_first_nodes_for = fail_first_nodes_for
        self.failed = False

    def complete_json(self, prompt: str) -> dict:
        self.calls.append(prompt)
        if "procedure_stitching" in prompt:
            return {"standard_id": _field(prompt, "Standard ID"), "edges": [], "diagnostics": []}
        section_id = _field(prompt, "Section ID")
        chunk_id = _field(prompt, "Chunk ID")
        if '"same_as"' in prompt or "Candidates:" in prompt:
            return {"section_id": section_id, "chunk_id": chunk_id, "same_as": []}
        if '"edges"' in prompt:
            return {
                "section_id": section_id,
                "chunk_id": chunk_id,
                "edges": [
                    {
                        "source": "n1",
                        "target": section_id,
                        "edge_type": "defines",
                        "label": "defined in section",
                        "description": "",
                        "evidence": "拟测量的量" if "被测量" in prompt else "source evidence",
                        "condition_text": "",
                        "modality": "none",
                        "default_value": "",
                        "via": "",
                        "extra": {"reason": "mock relation"},
                    }
                ],
            }
        if self.fail_first_nodes_for and self.fail_first_nodes_for in chunk_id and not self.failed:
            self.failed = True
            raise RuntimeError("planned node extraction failure")
        return {
            "section_id": section_id,
            "chunk_id": chunk_id,
            "nodes": [
                {
                    "local_id": "n1",
                    "type": "operation" if "评定" in prompt or "计算" in prompt else "concept",
                    "name": "B 类标准不确定度评定" if "B 类" in prompt else "被测量",
                    "artifact_type": None,
                    "description": "mock node",
                    "keywords": ["u_B"] if "B 类" in prompt else [],
                    "extra": {"purpose": "mock procedural detail"} if "B 类" in prompt else {},
                    "evidence": "B 类标准不确定度 u_B 可由公式" if "B 类" in prompt else "拟测量的量",
                    "section_id": section_id,
                }
            ],
        }


def _field(prompt: str, label: str) -> str:
    matches = re.findall(rf"{label}:\s*(.+)", prompt)
    if not matches:
        raise AssertionError(f"{label} missing from prompt")
    return matches[-1].strip()
