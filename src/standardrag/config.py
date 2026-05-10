from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values


DEFAULT_LLM_BINDING = "openai"
DEFAULT_LLM_HOST = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_LLM_MODEL = "qwen3.6-plus"
DEFAULT_LLM_TIMEOUT = 600.0
DEFAULT_LLM_STREAM = True
DEFAULT_EMBEDDING_BINDING = "openai"
DEFAULT_EMBEDDING_HOST = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_EMBEDDING_MODEL = "text-embedding-v3"
DEFAULT_EMBEDDING_DIM = 1024
DEFAULT_EMBEDDING_TOKEN_LIMIT = 8192


@dataclass(frozen=True)
class Settings:
    db_path: Path
    lancedb_path: Path
    env_path: Path | None
    llm_binding: str
    llm_host: str
    llm_api_key: str | None
    llm_model: str
    llm_timeout: float
    llm_temperature: float
    llm_max_tokens: int | None
    llm_stream: bool
    embedding_binding: str
    embedding_host: str
    embedding_api_key: str | None
    embedding_model: str
    embedding_dim: int
    embedding_token_limit: int
    embedding_timeout: float
    embedding_batch_num: int
    embedding_send_dim: bool
    extract_workers: int
    embed_workers: int
    retry_max_attempts: int
    retry_backoff_seconds: float
    cache_dir: Path


def discover_project_env(start: Path | None = None) -> Path | None:
    cwd = (start or Path.cwd()).resolve()
    env_path = cwd / ".env"
    return env_path if env_path.exists() else None


def _merged_env(env_path: Path | None) -> dict[str, str]:
    file_values: dict[str, str] = {}
    if env_path is not None:
        file_values = {k: v for k, v in dotenv_values(env_path).items() if v is not None}
    return {**file_values, **os.environ}


def _int_env(values: dict[str, str], key: str, default: int) -> int:
    raw = values.get(key)
    return int(raw) if raw not in (None, "") else default


def _float_env(values: dict[str, str], key: str, default: float) -> float:
    raw = values.get(key)
    return float(raw) if raw not in (None, "") else default


def _bool_env(values: dict[str, str], key: str, default: bool) -> bool:
    raw = values.get(key)
    if raw in (None, ""):
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def load_settings(start: Path | None = None) -> Settings:
    env_path = discover_project_env(start)
    values = _merged_env(env_path)
    cwd = (start or Path.cwd()).resolve()
    db_path = Path(values.get("STANDARDRAG_DB_PATH", cwd / "data" / "standardrag.sqlite"))
    lancedb_path = Path(values.get("STANDARDRAG_LANCEDB_PATH", cwd / "data" / "lancedb"))
    cache_dir = Path(values.get("STANDARDRAG_CACHE_DIR", cwd / "data" / "cache"))
    return Settings(
        db_path=db_path,
        lancedb_path=lancedb_path,
        env_path=env_path,
        llm_binding=values.get("LLM_BINDING", DEFAULT_LLM_BINDING),
        llm_host=values.get("LLM_BINDING_HOST", DEFAULT_LLM_HOST),
        llm_api_key=values.get("LLM_BINDING_API_KEY"),
        llm_model=values.get("LLM_MODEL", DEFAULT_LLM_MODEL),
        llm_timeout=_float_env(values, "LLM_TIMEOUT", DEFAULT_LLM_TIMEOUT),
        llm_temperature=_float_env(values, "OPENAI_LLM_TEMPERATURE", 0.0),
        llm_max_tokens=(
            _int_env(values, "OPENAI_LLM_MAX_TOKENS", 0)
            or _int_env(values, "OPENAI_LLM_MAX_COMPLETION_TOKENS", 0)
            or None
        ),
        llm_stream=_bool_env(values, "LLM_STREAM", DEFAULT_LLM_STREAM),
        embedding_binding=values.get("EMBEDDING_BINDING", DEFAULT_EMBEDDING_BINDING),
        embedding_host=values.get("EMBEDDING_BINDING_HOST", DEFAULT_EMBEDDING_HOST),
        embedding_api_key=values.get("EMBEDDING_BINDING_API_KEY"),
        embedding_model=values.get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        embedding_dim=_int_env(values, "EMBEDDING_DIM", DEFAULT_EMBEDDING_DIM),
        embedding_token_limit=_int_env(values, "EMBEDDING_TOKEN_LIMIT", DEFAULT_EMBEDDING_TOKEN_LIMIT),
        embedding_timeout=_float_env(values, "EMBEDDING_TIMEOUT", 60.0),
        embedding_batch_num=_int_env(values, "EMBEDDING_BATCH_NUM", 10),
        embedding_send_dim=_bool_env(values, "EMBEDDING_SEND_DIM", True),
        extract_workers=_int_env(values, "STANDARDRAG_EXTRACT_WORKERS", 4),
        embed_workers=_int_env(values, "STANDARDRAG_EMBED_WORKERS", 4),
        retry_max_attempts=_int_env(values, "STANDARDRAG_RETRY_MAX_ATTEMPTS", 3),
        retry_backoff_seconds=_float_env(values, "STANDARDRAG_RETRY_BACKOFF_SECONDS", 0.5),
        cache_dir=cache_dir,
    )
