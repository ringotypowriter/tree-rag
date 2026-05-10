from __future__ import annotations

from standardrag.config import load_settings


def test_settings_read_project_env(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_TIMEOUT", raising=False)
    monkeypatch.delenv("LLM_STREAM", raising=False)
    project_env = tmp_path / ".env"
    project_env.write_text("LLM_TIMEOUT=321\nLLM_STREAM=false\n", encoding="utf-8")

    settings = load_settings(tmp_path)

    assert settings.env_path == project_env
    assert settings.llm_timeout == 321.0
    assert settings.llm_stream is False


def test_settings_do_not_read_lightrag_env(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_TIMEOUT", raising=False)
    lightrag_dir = tmp_path / "LightRAG"
    lightrag_dir.mkdir()
    (lightrag_dir / ".env").write_text("LLM_TIMEOUT=60\n", encoding="utf-8")

    settings = load_settings(tmp_path)

    assert settings.env_path is None
    assert settings.llm_timeout == 600.0
