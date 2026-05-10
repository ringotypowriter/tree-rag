from __future__ import annotations

import json
from typing import Protocol

import httpx

from standardrag.config import Settings
from standardrag.schemas import parse_json_object


class LLMClient(Protocol):
    model: str

    def complete_json(self, prompt: str) -> dict:
        ...


class OpenAICompatibleLLM:
    def __init__(self, settings: Settings):
        if settings.llm_binding != "openai":
            raise ValueError(f"unsupported LLM binding for MVP: {settings.llm_binding}")
        if not settings.llm_api_key:
            raise ValueError("LLM_BINDING_API_KEY is required for extraction")
        self.model = settings.llm_model
        self.host = settings.llm_host.rstrip("/")
        self.api_key = settings.llm_api_key
        self.timeout = settings.llm_timeout
        self.temperature = settings.llm_temperature
        self.max_tokens = settings.llm_max_tokens
        self.stream = settings.llm_stream

    def complete_json(self, prompt: str) -> dict:
        body: dict = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "Return only valid JSON. Do not include explanations."},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
        }
        if self.max_tokens is not None:
            body["max_tokens"] = self.max_tokens
        if self.stream:
            body["stream"] = True
            content = self._complete_json_streaming(body)
            return parse_json_object(content)
        response = httpx.post(
            f"{self.host}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=body,
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        content = payload["choices"][0]["message"]["content"]
        return parse_json_object(content)

    def _complete_json_streaming(self, body: dict) -> str:
        parts: list[str] = []
        with httpx.stream(
            "POST",
            f"{self.host}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=body,
            timeout=httpx.Timeout(connect=30.0, read=None, write=self.timeout, pool=30.0),
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                parts.append(_stream_content_from_line(line))
        return "".join(parts)


def _stream_content_from_line(line: str) -> str:
    stripped = line.strip()
    if not stripped or stripped.startswith(":"):
        return ""
    if not stripped.startswith("data:"):
        return ""
    data = stripped.removeprefix("data:").strip()
    if data == "[DONE]":
        return ""
    payload = json.loads(data)
    choices = payload.get("choices")
    if not choices:
        return ""
    delta = choices[0].get("delta") or {}
    content = delta.get("content")
    return content if isinstance(content, str) else ""
