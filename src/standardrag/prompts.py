from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PromptTemplate:
    version: str
    text: str

    def render(self, **values: str) -> str:
        rendered = self.text
        for key, value in values.items():
            rendered = rendered.replace("{{" + key + "}}", value)
        return rendered


def load_prompt(path: Path) -> PromptTemplate:
    text = path.read_text(encoding="utf-8")
    first_line = text.splitlines()[0].strip() if text.splitlines() else ""
    prefix = "PROMPT_VERSION:"
    if not first_line.startswith(prefix):
        raise ValueError(f"prompt is missing {prefix} header: {path}")
    version = first_line.removeprefix(prefix).strip()
    return PromptTemplate(version=version, text=text)


def default_prompt_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "prompts"
