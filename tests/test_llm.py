from __future__ import annotations

from standardrag.config import load_settings
from standardrag.llm import _stream_content_from_line


def test_default_llm_timeout_is_ten_minutes(monkeypatch):
    monkeypatch.delenv("LLM_TIMEOUT", raising=False)

    settings = load_settings()

    assert settings.llm_timeout == 600.0


def test_stream_content_ignores_reasoning_deltas():
    reasoning = 'data: {"choices":[{"delta":{"reasoning_content":"thinking..."}}]}'
    content = 'data: {"choices":[{"delta":{"content":"{\\"ok\\": true}"}}]}'

    assert _stream_content_from_line(reasoning) == ""
    assert _stream_content_from_line(content) == '{"ok": true}'
